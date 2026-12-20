"""FLARE-direct engine using Qwen/Qwen2.5-3B-Instruct with exact token probabilities."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_loader import BM25Retriever


SYSTEM_PROMPT = (
    "You are a concise and accurate question-answering assistant. "
    "Answer the multi-hop question step by step in 1 to 3 short sentences, "
    "and always finish with the exact format: 'So the answer is: <short answer>'."
)

_ABBREV_RE = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|No|vs|etc|Inc|Ltd|U\.S|U\.K)\.|(?:\b[A-Z]\.))$",
    re.IGNORECASE,
)
_FINAL_ANSWER_RE = re.compile(
    r"(?:so\s+the\s+(?:final\s+)?answer\s+is|final\s+answer\s*:)",
    re.IGNORECASE,
)


@dataclass
class TokenProb:
    """Single generated token with its decoded text and probability."""

    token_id: int
    text: str
    logprob: float
    prob: float


@dataclass
class GenerationResult:
    """Standardized output returned by all four experimental methods."""

    prediction: str
    latency_sec: float
    generated_tokens: int
    num_retrievals: int


def _slice_first_sentence(
    token_probs: Sequence[TokenProb],
    eos_reached: bool,
) -> Tuple[str, List[TokenProb], bool]:
    """Slice a token stream to the end of the first complete sentence.

    Returns:
        (sentence_text, sentence_token_probs, hit_eos_within_sentence)
    """
    if not token_probs:
        return "", [], eos_reached

    acc_text = ""
    sliced: List[TokenProb] = []

    for idx, tp in enumerate(token_probs):
        acc_text += tp.text
        sliced.append(tp)

        stripped = acc_text.strip()
        if len(stripped) < 4:
            continue

        # Newline after non-empty content terminates the tentative sentence
        if "\n" in tp.text and stripped:
            # Trim trailing text after the first newline if the token bundled more text
            before_nl = acc_text.split("\n", 1)[0]
            is_last = idx == len(token_probs) - 1
            return before_nl, sliced, (eos_reached and is_last)

        # Check for sentence-ending punctuation
        if stripped[-1] in ".!?":
            # Avoid splitting on abbreviations (e.g., "Dr.", "U.S.") or decimals
            if stripped[-1] == "." and _ABBREV_RE.search(stripped):
                continue
            # If the next token starts with a digit, this '.' is likely a decimal point
            if (
                stripped[-1] == "."
                and idx + 1 < len(token_probs)
                and token_probs[idx + 1].text[:1].isdigit()
            ):
                continue
            is_last = idx == len(token_probs) - 1
            return acc_text, sliced, (eos_reached and is_last)

    return acc_text, sliced, eos_reached


def _build_masked_query(
    sentence_text: str,
    sentence_tokens: Sequence[TokenProb],
    beta: float,
    use_masking: bool,
    fallback_question: str,
) -> str:
    """Construct the BM25 query from a tentative sentence, optionally masking low-prob tokens."""
    if not use_masking:
        query = sentence_text.strip()
        return query if re.search(r"[a-zA-Z0-9]", query) else fallback_question

    kept_parts = [tp.text for tp in sentence_tokens if tp.prob >= beta]
    masked_query = " ".join("".join(kept_parts).split()).strip()
    if not re.search(r"[a-zA-Z0-9]", masked_query):
        return fallback_question
    return masked_query


class FLAREEngine:
    """Runs no_retrieval, single_rag, flare_direct, and flare_no_mask with Qwen2.5-3B-Instruct."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        dtype: torch.dtype = torch.float16,
        device_map: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device_map,
        )
        self.model.eval()
        self._special_ids = set(self.tokenizer.all_special_ids)

    def _build_prompt(
        self,
        question: str,
        passages: Optional[Sequence[str]] = None,
        assistant_prefix: str = "",
    ) -> str:
        """Format chat prompt with optional retrieved passages and assistant continuation prefix."""
        if passages:
            context_block = "\n".join(
                f"[{i + 1}] {doc}" for i, doc in enumerate(passages)
            )
            user_content = (
                f"Reference Passages:\n{context_block}\n\n"
                f"Question: {question}\n"
                "Answer concisely using the reference passages when helpful, and end with "
                "'So the answer is: <short answer>'."
            )
        else:
            user_content = (
                f"Question: {question}\n"
                "Answer concisely step by step, and end with "
                "'So the answer is: <short answer>'."
            )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return prompt + assistant_prefix

    def _generate_with_probs(
        self,
        prompt: str,
        max_new_tokens: int = 64,
    ) -> Tuple[str, List[TokenProb], int, bool]:
        """Run greedy generation and compute exact per-token probabilities via transition scores.

        Returns:
            (decoded_text, token_probs, total_generated_tokens, eos_reached)
        """
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            transition_scores = self.model.compute_transition_scores(
                outputs.sequences,
                outputs.scores,
                normalize_logits=True,
            )

        generated_ids = outputs.sequences[0][input_len:].tolist()
        logprobs = transition_scores[0].tolist()

        token_probs: List[TokenProb] = []
        eos_reached = False

        for tok_id, lp in zip(generated_ids, logprobs):
            if tok_id in self._special_ids:
                eos_reached = True
                break
            lp_val = float(lp)
            prob = math.exp(lp_val) if math.isfinite(lp_val) else 0.0
            tok_text = self.tokenizer.decode([tok_id], skip_special_tokens=True)
            token_probs.append(
                TokenProb(
                    token_id=tok_id,
                    text=tok_text,
                    logprob=lp_val,
                    prob=prob,
                )
            )

        decoded_text = "".join(tp.text for tp in token_probs)
        return decoded_text, token_probs, len(generated_ids), eos_reached

    def no_retrieval(
        self,
        question: str,
        max_new_tokens: int = 128,
    ) -> GenerationResult:
        """Baseline 1: Direct generation without any retrieval."""
        start = time.perf_counter()
        prompt = self._build_prompt(question=question, passages=None)
        text, _, gen_tokens, _ = self._generate_with_probs(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
        return GenerationResult(
            prediction=text.strip(),
            latency_sec=time.perf_counter() - start,
            generated_tokens=gen_tokens,
            num_retrievals=0,
        )

    def single_rag(
        self,
        question: str,
        retriever: BM25Retriever,
        top_k: int = 2,
        max_new_tokens: int = 128,
    ) -> GenerationResult:
        """Baseline 2: Retrieve once using the original question, then answer."""
        start = time.perf_counter()
        passages = retriever.retrieve(question, top_k=top_k)
        prompt = self._build_prompt(question=question, passages=passages)
        text, _, gen_tokens, _ = self._generate_with_probs(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
        return GenerationResult(
            prediction=text.strip(),
            latency_sec=time.perf_counter() - start,
            generated_tokens=gen_tokens,
            num_retrievals=1,
        )

    def _run_flare(
        self,
        question: str,
        retriever: BM25Retriever,
        use_masking: bool = True,
        theta: float = 0.2,
        beta: float = 0.4,
        top_k: int = 2,
        max_retrievals: int = 4,
        max_steps: int = 6,
        max_sentence_tokens: int = 48,
    ) -> GenerationResult:
        """Shared FLARE-direct loop supporting both full masking and no-mask ablation."""
        start = time.perf_counter()
        generated_so_far = ""
        accumulated_passages: List[str] = []
        seen_passages = set()
        total_gen_tokens = 0
        num_retrievals = 0

        for _ in range(max_steps):
            # Step 1: Generate tentative next sentence
            draft_prompt = self._build_prompt(
                question=question,
                passages=accumulated_passages if accumulated_passages else None,
                assistant_prefix=generated_so_far,
            )
            _, draft_tokens, n_tok, draft_eos = self._generate_with_probs(
                prompt=draft_prompt,
                max_new_tokens=max_sentence_tokens,
            )
            total_gen_tokens += n_tok

            tentative_sent, sent_tokens, sent_eos = _slice_first_sentence(
                draft_tokens, draft_eos
            )
            if not tentative_sent.strip():
                break

            min_prob = min((tp.prob for tp in sent_tokens), default=1.0)
            should_retrieve = (min_prob < theta) and (num_retrievals < max_retrievals)

            if should_retrieve:
                # Step 2: Build query (masked or unmasked) and retrieve top-k passages
                query = _build_masked_query(
                    sentence_text=tentative_sent,
                    sentence_tokens=sent_tokens,
                    beta=beta,
                    use_masking=use_masking,
                    fallback_question=question,
                )
                new_docs = retriever.retrieve(query, top_k=top_k)
                num_retrievals += 1

                for doc in new_docs:
                    if doc not in seen_passages:
                        seen_passages.add(doc)
                        accumulated_passages.append(doc)
                # Keep context bounded for T4 15GB VRAM
                active_passages = accumulated_passages[-6:]

                # Step 3: Regenerate the next sentence conditioned on retrieved passages
                regen_prompt = self._build_prompt(
                    question=question,
                    passages=active_passages,
                    assistant_prefix=generated_so_far,
                )
                _, regen_tokens, n_regen_tok, regen_eos = self._generate_with_probs(
                    prompt=regen_prompt,
                    max_new_tokens=max_sentence_tokens,
                )
                total_gen_tokens += n_regen_tok

                accepted_sent, _, accepted_eos = _slice_first_sentence(
                    regen_tokens, regen_eos
                )
                if not accepted_sent.strip():
                    accepted_sent = tentative_sent
                    accepted_eos = sent_eos
            else:
                accepted_sent = tentative_sent
                accepted_eos = sent_eos

            # Append accepted sentence cleanly to prefix
            if (
                generated_so_far
                and not generated_so_far[-1].isspace()
                and not accepted_sent[0].isspace()
            ):
                generated_so_far += " " + accepted_sent
            else:
                generated_so_far += accepted_sent

            # Stop if EOS reached or final answer phrase produced
            if accepted_eos or _FINAL_ANSWER_RE.search(accepted_sent):
                break

        return GenerationResult(
            prediction=generated_so_far.strip(),
            latency_sec=time.perf_counter() - start,
            generated_tokens=total_gen_tokens,
            num_retrievals=num_retrievals,
        )

    def flare_direct(
        self,
        question: str,
        retriever: BM25Retriever,
        theta: float = 0.2,
        beta: float = 0.4,
        top_k: int = 2,
        max_retrievals: int = 4,
    ) -> GenerationResult:
        """Full FLARE-direct with low-probability token masking (beta=0.4)."""
        return self._run_flare(
            question=question,
            retriever=retriever,
            use_masking=True,
            theta=theta,
            beta=beta,
            top_k=top_k,
            max_retrievals=max_retrievals,
        )

    def flare_no_mask(
        self,
        question: str,
        retriever: BM25Retriever,
        theta: float = 0.2,
        beta: float = 0.4,
        top_k: int = 2,
        max_retrievals: int = 4,
    ) -> GenerationResult:
        """Ablation: FLARE-direct with masking disabled (use_masking=False)."""
        return self._run_flare(
            question=question,
            retriever=retriever,
            use_masking=False,
            theta=theta,
            beta=beta,
            top_k=top_k,
            max_retrievals=max_retrievals,
        )

    def run_method(
        self,
        method: str,
        question: str,
        retriever: BM25Retriever,
        theta: float = 0.2,
        beta: float = 0.4,
        top_k: int = 2,
        max_retrievals: int = 4,
    ) -> GenerationResult:
        """Dispatch by method name."""
        dispatch: Dict[str, object] = {
            "no_retrieval": lambda: self.no_retrieval(question),
            "single_rag": lambda: self.single_rag(question, retriever, top_k=top_k),
            "flare_direct": lambda: self.flare_direct(
                question,
                retriever,
                theta=theta,
                beta=beta,
                top_k=top_k,
                max_retrievals=max_retrievals,
            ),
            "flare_no_mask": lambda: self.flare_no_mask(
                question,
                retriever,
                theta=theta,
                beta=beta,
                top_k=top_k,
                max_retrievals=max_retrievals,
            ),
        }
        if method not in dispatch:
            raise ValueError(f"Unknown method: {method}. Expected one of {list(dispatch)}")
        return dispatch[method]()  # type: ignore[operator]
