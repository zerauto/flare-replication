"""FLARE-direct engine (v2) with forced finalization and query logging."""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    hit_step_limit: bool = False
    used_forced_finalize: bool = False
    queries_log: List[Dict[str, Any]] = field(default_factory=list)

    def queries_log_json(self) -> str:
        """Serialize queries_log to a compact JSON string for CSV storage."""
        return json.dumps(self.queries_log, ensure_ascii=False)


def _slice_first_sentence(
    token_probs: Sequence[TokenProb],
    eos_reached: bool,
) -> Tuple[str, List[TokenProb], bool]:
    """Slice a token stream to the end of the first complete sentence.

    Safely ignores leading whitespace/newlines so continuation steps do not
    prematurely terminate with an empty sentence.

    Returns:
        (sentence_text, sentence_token_probs, hit_eos_within_sentence)
    """
    if not token_probs:
        return "", [], eos_reached

    acc_text = ""
    sliced: List[TokenProb] = []
    seen_non_ws = False

    for idx, tp in enumerate(token_probs):
        acc_text += tp.text
        sliced.append(tp)

        if not seen_non_ws:
            if tp.text.strip():
                seen_non_ws = True
            else:
                continue

        stripped = acc_text.strip()
        if len(stripped) < 4:
            continue

        # Newline after non-empty content terminates the tentative sentence
        if "\n" in tp.text:
            # Preserve leading whitespace, cut only at the first newline AFTER non-ws text
            leading_len = len(acc_text) - len(acc_text.lstrip(" \t\r\n"))
            body = acc_text[leading_len:]
            nl_pos = body.find("\n")
            if nl_pos != -1:
                sentence = acc_text[: leading_len + nl_pos]
                is_last = idx == len(token_probs) - 1
                return sentence, sliced, (eos_reached and is_last)

        # Check for sentence-ending punctuation
        if stripped[-1] in ".!?":
            # Avoid splitting on abbreviations (e.g., "Dr.", "U.S.") or decimals
            if stripped[-1] == "." and _ABBREV_RE.search(stripped):
                continue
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
        query = " ".join(sentence_text.split()).strip()
        return query if re.search(r"[a-zA-Z0-9]", query) else fallback_question

    kept_parts = [tp.text for tp in sentence_tokens if tp.prob >= beta]
    masked_query = " ".join("".join(kept_parts).split()).strip()
    if not re.search(r"[a-zA-Z0-9]", masked_query):
        return fallback_question
    return masked_query


class FLAREEngine:
    """Runs no_retrieval, single_rag, flare_direct, and flare_no_mask."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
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

    def _build_finalize_prompt(
        self,
        question: str,
        reasoning_so_far: str,
        passages: Optional[Sequence[str]] = None,
    ) -> str:
        """Build a concise prompt forcing the model to output only the final answer line."""
        parts: List[str] = []
        if passages:
            context_block = "\n".join(
                f"[{i + 1}] {doc}" for i, doc in enumerate(passages)
            )
            parts.append(f"Reference Passages:\n{context_block}")
        parts.append(f"Question: {question}")
        if reasoning_so_far.strip():
            parts.append(f"Reasoning so far:\n{reasoning_so_far.strip()}")
        parts.append(
            "Based on the above, output ONLY the final answer in the exact format:\n"
            "So the answer is: <short answer>"
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "Output only one line in the exact format "
                    "'So the answer is: <short answer>' with no extra explanation."
                ),
            },
            {"role": "user", "content": "\n\n".join(parts)},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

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
            hit_step_limit=False,
            used_forced_finalize=False,
            queries_log=[],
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
            hit_step_limit=False,
            used_forced_finalize=False,
            queries_log=[{"step": 1, "query": question}],
        )

    def _run_flare(
        self,
        question: str,
        retriever: BM25Retriever,
        use_masking: bool = True,
        theta: float = 0.2,
        beta: float = 0.4,
        top_k: int = 2,
        max_retrievals: int = 6,
        max_steps: int = 12,
        max_sentence_tokens: int = 48,
    ) -> GenerationResult:
        """Shared FLARE-direct loop supporting masking ablation, query logs, and forced finalize."""
        start = time.perf_counter()
        generated_so_far = ""
        accumulated_passages: List[str] = []
        seen_passages = set()
        queries_log: List[Dict[str, Any]] = []
        total_gen_tokens = 0
        num_retrievals = 0
        stopped_naturally = False

        for step_idx in range(1, max_steps + 1):
            active_passages = accumulated_passages[-6:] if accumulated_passages else None

            # Step 1: Generate tentative next sentence
            draft_prompt = self._build_prompt(
                question=question,
                passages=active_passages,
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
                stopped_naturally = True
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
                queries_log.append(
                    {
                        "step": step_idx,
                        "min_prob": round(min_prob, 4),
                        "draft": " ".join(tentative_sent.split()),
                        "query": query,
                    }
                )
                new_docs = retriever.retrieve(query, top_k=top_k)
                num_retrievals += 1

                for doc in new_docs:
                    if doc not in seen_passages:
                        seen_passages.add(doc)
                        accumulated_passages.append(doc)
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
            clean_sent = accepted_sent.lstrip("\r\n")
            if (
                generated_so_far
                and not generated_so_far[-1].isspace()
                and clean_sent
                and not clean_sent[0].isspace()
            ):
                generated_so_far += " " + clean_sent
            else:
                generated_so_far += clean_sent

            # Stop if EOS reached or final answer phrase produced
            if accepted_eos or _FINAL_ANSWER_RE.search(clean_sent):
                stopped_naturally = True
                break

        has_final_answer = bool(_FINAL_ANSWER_RE.search(generated_so_far))
        hit_step_limit = (not stopped_naturally) and (not has_final_answer)
        used_forced_finalize = False

        # Fair forced-finalize: if no final answer format was produced, ask once concisely
        # and include both latency and generated tokens in total metrics.
        if not has_final_answer:
            finalize_prompt = self._build_finalize_prompt(
                question=question,
                reasoning_so_far=generated_so_far,
                passages=accumulated_passages[-6:] if accumulated_passages else None,
            )
            fin_text, _, n_fin_tok, _ = self._generate_with_probs(
                prompt=finalize_prompt,
                max_new_tokens=32,
            )
            total_gen_tokens += n_fin_tok
            used_forced_finalize = True

            fin_clean = fin_text.strip()
            if fin_clean:
                if not _FINAL_ANSWER_RE.search(fin_clean):
                    fin_clean = f"So the answer is: {fin_clean}"
                if generated_so_far.strip():
                    generated_so_far = generated_so_far.rstrip() + "\n" + fin_clean
                else:
                    generated_so_far = fin_clean

        return GenerationResult(
            prediction=generated_so_far.strip(),
            latency_sec=time.perf_counter() - start,
            generated_tokens=total_gen_tokens,
            num_retrievals=num_retrievals,
            hit_step_limit=hit_step_limit,
            used_forced_finalize=used_forced_finalize,
            queries_log=queries_log,
        )

    def flare_direct(
        self,
        question: str,
        retriever: BM25Retriever,
        theta: float = 0.2,
        beta: float = 0.4,
        top_k: int = 2,
        max_retrievals: int = 6,
        max_steps: int = 12,
    ) -> GenerationResult:
        """Full FLARE-direct with low-probability token masking."""
        return self._run_flare(
            question=question,
            retriever=retriever,
            use_masking=True,
            theta=theta,
            beta=beta,
            top_k=top_k,
            max_retrievals=max_retrievals,
            max_steps=max_steps,
        )

    def flare_no_mask(
        self,
        question: str,
        retriever: BM25Retriever,
        theta: float = 0.2,
        beta: float = 0.4,
        top_k: int = 2,
        max_retrievals: int = 6,
        max_steps: int = 12,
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
            max_steps=max_steps,
        )

    def run_method(
        self,
        method: str,
        question: str,
        retriever: BM25Retriever,
        theta: float = 0.2,
        beta: float = 0.4,
        top_k: int = 2,
        max_retrievals: int = 6,
        max_steps: int = 12,
    ) -> GenerationResult:
        """Dispatch by method name."""
        dispatch: Dict[str, Any] = {
            "no_retrieval": lambda: self.no_retrieval(question),
            "single_rag": lambda: self.single_rag(question, retriever, top_k=top_k),
            "flare_direct": lambda: self.flare_direct(
                question,
                retriever,
                theta=theta,
                beta=beta,
                top_k=top_k,
                max_retrievals=max_retrievals,
                max_steps=max_steps,
            ),
            "flare_no_mask": lambda: self.flare_no_mask(
                question,
                retriever,
                theta=theta,
                beta=beta,
                top_k=top_k,
                max_retrievals=max_retrievals,
                max_steps=max_steps,
            ),
        }
        if method not in dispatch:
            raise ValueError(f"Unknown method: {method}. Expected one of {list(dispatch)}")
        return dispatch[method]()
