"""FLARE-direct engine (v2.1) with anti-refusal recovery, boilerplate filtering, and doc_titles logging."""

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
    "You are a concise and accurate multi-hop question-answering assistant. "
    "Reason directly using concrete facts (avoid filler planning sentences like 'First, we need to identify...'). "
    "Answer in 1 to 4 short factual sentences, and finish with the exact format: "
    "'So the answer is: <short answer>'. "
    "Never output 'Information not provided', 'No information available', or 'Unknown'."
)

_ABBREV_RE = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|No|vs|etc|Inc|Ltd|U\.S|U\.K)\.|(?:\b[A-Z]\.))$",
    re.IGNORECASE,
)
_FINAL_ANSWER_RE = re.compile(
    r"(?:so\s+the\s+(?:final\s+)?answer\s+is|final\s+answer\s*:)",
    re.IGNORECASE,
)
_REFUSAL_RE = re.compile(
    r"(?:information\s+not\s+provided|information\s+not\s+applicable|"
    r"no\s+information\s+available|not\s+applicable|"
    r"not\s+provided\s+in\s+the|not\s+mentioned\s+in\s+the|"
    r"not\s+specified\s+in\s+the|does\s+not\s+(?:provide|mention|contain)|"
    r"cannot\s+be\s+determined|cannot\s+determine|unable\s+to\s+determine|"
    r"insufficient\s+information|\bunknown\b|\bn/a\b|not\s+available)",
    re.IGNORECASE,
)
_BOILERPLATE_PATTERNS = [
    re.compile(r"\bstep\s*\d+\s*[:\-]?", re.IGNORECASE),
    re.compile(
        r"\b(?:first|second|third|next|then|finally|therefore|thus|however)\s*,?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:to\s+(?:determine|find|answer)\s+(?:which|who|what|when|where|whether)[^,.!?]*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:we\s+need\s+to|let'?s|i\s+need\s+to)\s+(?:identify|find|determine|check|compare|know)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:identify|find|determine|compare)\s+(?:the\s+)?(?:two|both)?\b",
        re.IGNORECASE,
    ),
]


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


def _extract_doc_title(doc: str) -> str:
    """Extract the passage title from 'Title: body' format for concise logging."""
    if ":" in doc:
        title = doc.split(":", 1)[0].strip()
        if title:
            return title[:80]
    return doc[:60].strip()


def _is_refusal_text(text: str) -> bool:
    """Return True if text contains a refusal/non-answer phrase."""
    return bool(text and _REFUSAL_RE.search(text))


def _clean_query_boilerplate(text: str) -> str:
    """Remove generic planning boilerplate so BM25 focuses on entities and facts."""
    cleaned = text
    for pat in _BOILERPLATE_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    cleaned = re.sub(r"[^\w\s'-]", " ", cleaned)
    return " ".join(cleaned.split()).strip()


def _slice_first_sentence(
    token_probs: Sequence[TokenProb],
    eos_reached: bool,
) -> Tuple[str, List[TokenProb], bool]:
    """Slice a token stream to the end of the first complete sentence.

    Safely ignores leading whitespace/newlines so continuation steps do not
    prematurely terminate with an empty sentence.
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

        if "\n" in tp.text:
            leading_len = len(acc_text) - len(acc_text.lstrip(" \t\r\n"))
            body = acc_text[leading_len:]
            nl_pos = body.find("\n")
            if nl_pos != -1:
                sentence = acc_text[: leading_len + nl_pos]
                is_last = idx == len(token_probs) - 1
                return sentence, sliced, (eos_reached and is_last)

        if stripped[-1] in ".!?":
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


_WORD_SPAN_RE = re.compile(r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*")


def _mask_low_prob_words(
    sentence_tokens: Sequence[TokenProb],
    beta: float,
) -> str:
    """Word-level masking using character offset spans.

    Reconstructs exact word/number spans from subword tokens. If ANY subword
    token overlapping a word or number has prob < beta, the ENTIRE word/number
    is removed. Surviving words are joined with a single space, preventing
    glued words (e.g. 'ofBreakup', 'byer') or truncated numbers (e.g. '196').
    """
    if not sentence_tokens:
        return ""

    full_text_parts: List[str] = []
    token_spans: List[Tuple[int, int, float]] = []
    cursor = 0
    for tp in sentence_tokens:
        t_text = tp.text
        end = cursor + len(t_text)
        full_text_parts.append(t_text)
        token_spans.append((cursor, end, tp.prob))
        cursor = end

    full_text = "".join(full_text_parts)
    kept_words: List[str] = []

    for match in _WORD_SPAN_RE.finditer(full_text):
        w_start, w_end = match.span()
        # Any token overlapping [w_start, w_end) contributes to this word's min prob
        overlapping_probs = [
            prob
            for t_start, t_end, prob in token_spans
            if t_end > w_start and t_start < w_end
        ]
        if overlapping_probs and min(overlapping_probs) >= beta:
            kept_words.append(match.group(0))

    return " ".join(kept_words)


def _build_masked_query(
    sentence_text: str,
    sentence_tokens: Sequence[TokenProb],
    beta: float,
    use_masking: bool,
    fallback_question: str,
) -> str:
    """Construct the BM25 query from a tentative sentence, filtering boilerplate and optionally masking."""
    if not use_masking:
        raw_query = _clean_query_boilerplate(sentence_text)
        tokens = re.findall(r"[a-zA-Z0-9]+", raw_query)
        return raw_query if len(tokens) >= 2 else fallback_question

    masked_words = _mask_low_prob_words(sentence_tokens, beta=beta)
    cleaned = _clean_query_boilerplate(masked_words)
    tokens = re.findall(r"[a-zA-Z0-9]+", cleaned)
    if len(tokens) < 2:
        return fallback_question
    return cleaned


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
        """Format chat prompt with anti-refusal guidance for partial/noisy passages."""
        if passages:
            context_block = "\n".join(
                f"[{i + 1}] {doc}" for i, doc in enumerate(passages)
            )
            user_content = (
                f"Reference Passages (may contain only partial clues or noise):\n"
                f"{context_block}\n\n"
                f"Question: {question}\n"
                "Instructions: Do NOT answer 'Information not provided', 'Unknown', or "
                "'No information available'. Extract any useful clues from the passages and "
                "combine them with your own knowledge to continue step-by-step factual reasoning. "
                "Only when you have reached a concrete conclusion, end with: "
                "'So the answer is: <short answer>'."
            )
        else:
            user_content = (
                f"Question: {question}\n"
                "Instructions: State the key facts step by step (skip generic planning sentences), "
                "never answer 'Unknown' or 'Information not provided', and end with: "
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
        """Build a concise prompt forcing a concrete short answer (forbidding refusal)."""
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
            "Match the question type concisely:\n"
            "- Yes/No question: output only 'yes' or 'no'.\n"
            "- Date/year question: output only the date or year.\n"
            "- Entity/place/person question: output only the concise entity name or place.\n"
            "Do NOT output 'unknown', 'not applicable', or 'Information not provided'; "
            "give your best concrete answer based on the question and clues.\n"
            "Output ONLY one line in the exact format:\n"
            "So the answer is: <short answer>"
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "Output only one line in the exact format "
                    "'So the answer is: <short answer>' with a concrete entity, date, or choice. "
                    "Never refuse or say information is not provided."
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
        """Run greedy generation and compute exact per-token probabilities via transition scores."""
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
        top_k: int = 4,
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
            queries_log=[
                {
                    "step": 1,
                    "query": question,
                    "doc_titles": [_extract_doc_title(d) for d in passages],
                }
            ],
        )

    def _run_flare(
        self,
        question: str,
        retriever: BM25Retriever,
        use_masking: bool = True,
        theta: float = 0.2,
        beta: float = 0.4,
        top_k: int = 4,
        max_retrievals: int = 6,
        max_steps: int = 12,
        max_sentence_tokens: int = 48,
    ) -> GenerationResult:
        """Shared FLARE-direct loop with anti-refusal recovery, doc_titles log, and forced finalize."""
        start = time.perf_counter()
        generated_so_far = ""
        accumulated_passages: List[str] = []
        seen_passages = set()
        queries_log: List[Dict[str, Any]] = []
        total_gen_tokens = 0
        num_retrievals = 0
        stopped_naturally = False
        recovery_attempted = False
        steps_taken = 0
        seen_sentences: set[str] = set()
        max_context_docs = max(8, top_k * 2)

        for step_idx in range(1, max_steps + 1):
            steps_taken = step_idx
            active_passages = (
                accumulated_passages[-max_context_docs:] if accumulated_passages else None
            )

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
                # Step 2: Build query (boilerplate-filtered, word-level masked or unmasked) and retrieve top-k
                query = _build_masked_query(
                    sentence_text=tentative_sent,
                    sentence_tokens=sent_tokens,
                    beta=beta,
                    use_masking=use_masking,
                    fallback_question=question,
                )
                new_docs = retriever.retrieve(query, top_k=top_k)
                num_retrievals += 1
                queries_log.append(
                    {
                        "step": step_idx,
                        "min_prob": round(min_prob, 4),
                        "draft": " ".join(tentative_sent.split()),
                        "query": query,
                        "doc_titles": [_extract_doc_title(d) for d in new_docs],
                    }
                )

                for doc in new_docs:
                    if doc not in seen_passages:
                        seen_passages.add(doc)
                        accumulated_passages.append(doc)
                active_passages = accumulated_passages[-max_context_docs:]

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

                # Anti-refusal recovery: try at most one question-based fallback retrieval;
                # if refusal persists or recovery was already tried, exit cleanly to forced-finalize
                # instead of spinning until max_steps.
                if _is_refusal_text(accepted_sent):
                    recovered = False
                    if (
                        not recovery_attempted
                        and num_retrievals < max_retrievals
                        and query != question
                    ):
                        recovery_attempted = True
                        fb_docs = retriever.retrieve(question, top_k=top_k)
                        num_retrievals += 1
                        queries_log.append(
                            {
                                "step": step_idx,
                                "recovery": True,
                                "query": question,
                                "doc_titles": [_extract_doc_title(d) for d in fb_docs],
                            }
                        )
                        for doc in fb_docs:
                            if doc not in seen_passages:
                                seen_passages.add(doc)
                                accumulated_passages.append(doc)
                        active_passages = accumulated_passages[-max_context_docs:]

                        fb_prompt = self._build_prompt(
                            question=question,
                            passages=active_passages,
                            assistant_prefix=generated_so_far,
                        )
                        _, fb_tokens, n_fb_tok, fb_eos = self._generate_with_probs(
                            prompt=fb_prompt,
                            max_new_tokens=max_sentence_tokens,
                        )
                        total_gen_tokens += n_fb_tok
                        fb_sent, _, fb_sent_eos = _slice_first_sentence(fb_tokens, fb_eos)
                        if fb_sent.strip() and not _is_refusal_text(fb_sent):
                            accepted_sent = fb_sent
                            accepted_eos = fb_sent_eos
                            recovered = True

                    if not recovered:
                        # Recovery already attempted or still refused: hand off to forced-finalize
                        break

                if not accepted_sent.strip():
                    accepted_sent = tentative_sent
                    accepted_eos = sent_eos
            else:
                accepted_sent = tentative_sent
                accepted_eos = sent_eos

            # Do not accept a refusal as a final stopping answer
            if _is_refusal_text(accepted_sent):
                break

            # Guard against repetitive / no-progress sentences that would spin until max_steps
            clean_sent = accepted_sent.lstrip("\r\n")
            norm_sent = " ".join(re.findall(r"[a-z0-9]+", clean_sent.lower()))
            if not norm_sent or norm_sent in seen_sentences:
                break
            seen_sentences.add(norm_sent)

            # Append accepted sentence cleanly to prefix
            if (
                generated_so_far
                and not generated_so_far[-1].isspace()
                and clean_sent
                and not clean_sent[0].isspace()
            ):
                generated_so_far += " " + clean_sent
            else:
                generated_so_far += clean_sent

            # Stop only on valid non-refusal final answer or natural EOS
            if _FINAL_ANSWER_RE.search(clean_sent) and not _is_refusal_text(clean_sent):
                stopped_naturally = True
                break
            if accepted_eos:
                stopped_naturally = True
                break

        has_valid_final_answer = bool(
            _FINAL_ANSWER_RE.search(generated_so_far)
        ) and not _is_refusal_text(
            generated_so_far.splitlines()[-1] if generated_so_far.strip() else ""
        )
        hit_step_limit = (
            (steps_taken >= max_steps)
            and (not stopped_naturally)
            and (not has_valid_final_answer)
        )
        used_forced_finalize = False

        # Fair forced-finalize: if no valid final answer format was produced, ask once concisely
        # and include both latency and generated tokens in total metrics.
        if not has_valid_final_answer:
            finalize_prompt = self._build_finalize_prompt(
                question=question,
                reasoning_so_far=generated_so_far,
                passages=accumulated_passages[-max_context_docs:] if accumulated_passages else None,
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
        top_k: int = 4,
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
        top_k: int = 4,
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
        top_k: int = 4,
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
