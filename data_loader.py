"""Dataset loading for 2WikiMultihopQA and local BM25 corpus construction."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Sequence, Tuple

from datasets import load_dataset
from rank_bm25 import BM25Okapi


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_bm25(text: str) -> List[str]:
    """Simple lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Lightweight local BM25 retriever built over collected 2WikiMultihopQA passages."""

    def __init__(self, documents: Sequence[str]) -> None:
        self.documents: List[str] = list(documents)
        self._tokenized_corpus: List[List[str]] = [
            tokenize_for_bm25(doc) for doc in self.documents
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self.documents else None

    def __len__(self) -> int:
        return len(self.documents)

    def retrieve(self, query: str, top_k: int = 2) -> List[str]:
        """Return the top-k passages for a query string."""
        if not self.documents or self._bm25 is None or top_k <= 0:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return self.documents[:top_k]

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )[:top_k]
        return [self.documents[idx] for idx in ranked_indices]


def _extract_paragraphs(context_field: Any) -> List[str]:
    """Parse 2WikiMultihopQA context field across common Hugging Face schemas."""
    if context_field is None:
        return []

    if isinstance(context_field, str):
        try:
            context_field = json.loads(context_field)
        except json.JSONDecodeError:
            text = context_field.strip()
            return [text] if text else []

    paragraphs: List[str] = []

    # Format 1: HotpotQA / framolfese style dict {"title": [...], "sentences": [[...], ...]}
    if isinstance(context_field, dict) and "title" in context_field and "sentences" in context_field:
        titles = context_field.get("title") or []
        sentences_list = context_field.get("sentences") or []
        for title, sents in zip(titles, sentences_list):
            body = " ".join(s.strip() for s in sents if isinstance(s, str) and s.strip())
            title_str = str(title).strip()
            if title_str and body:
                paragraphs.append(f"{title_str}: {body}")
            elif body:
                paragraphs.append(body)
        return paragraphs

    # Format 2: List of [title, sentences] or list of dicts / strings
    if isinstance(context_field, list):
        for item in context_field:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                title_str = str(item[0]).strip()
                sents = item[1]
                if isinstance(sents, list):
                    body = " ".join(str(s).strip() for s in sents if str(s).strip())
                else:
                    body = str(sents).strip()
                if title_str and body:
                    paragraphs.append(f"{title_str}: {body}")
                elif body:
                    paragraphs.append(body)
            elif isinstance(item, dict):
                title_str = str(item.get("title", "")).strip()
                sents = item.get("sentences") or item.get("text") or ""
                if isinstance(sents, list):
                    body = " ".join(str(s).strip() for s in sents if str(s).strip())
                else:
                    body = str(sents).strip()
                if title_str and body:
                    paragraphs.append(f"{title_str}: {body}")
                elif body:
                    paragraphs.append(body)
            elif isinstance(item, str) and item.strip():
                paragraphs.append(item.strip())

    return paragraphs


def _load_hf_split(dataset_name: str, split: str):
    """Load dataset split with automatic fallback across known HF 2WikiMultihopQA repos."""
    candidates = [
        (dataset_name, split),
        (dataset_name, "validation"),
        (dataset_name, "dev"),
        ("framolfese/2WikiMultihopQA", "validation"),
        ("xanhho/2WikiMultihopQA", "dev"),
        ("xanhho/2WikiMultihopQA", "validation"),
    ]
    seen = set()
    last_err: Exception | None = None

    for repo, sp in candidates:
        if (repo, sp) in seen:
            continue
        seen.add((repo, sp))
        try:
            return load_dataset(repo, split=sp)
        except Exception as exc:  # noqa: BLE001
            last_err = exc

    raise RuntimeError(
        f"Failed to load 2WikiMultihopQA dataset (tried {list(seen)}): {last_err}"
    )


def load_2wikimultihopqa(
    num_samples: int = 30,
    split: str = "validation",
    seed: int = 42,
    dataset_name: str = "framolfese/2WikiMultihopQA",
) -> Tuple[List[Dict[str, str]], BM25Retriever]:
    """Load a deterministic subset of 2WikiMultihopQA and build a local BM25 corpus.

    Args:
        num_samples: Number of QA examples to sample (default: 30).
        split: Preferred dataset split ("validation" or "dev").
        seed: Random seed for deterministic shuffling/sampling.
        dataset_name: Hugging Face dataset repository ID.

    Returns:
        Tuple of (samples, retriever) where each sample is a dict containing
        `id`, `question`, `answer`, and `type`, and `retriever` is a `BM25Retriever`
        indexed over all deduplicated context paragraphs from the sampled questions.
    """
    dataset = _load_hf_split(dataset_name=dataset_name, split=split)
    actual_n = min(num_samples, len(dataset))
    subset = dataset.shuffle(seed=seed).select(range(actual_n))

    samples: List[Dict[str, str]] = []
    corpus_docs: List[str] = []
    seen_docs = set()

    for idx, row in enumerate(subset):
        sample_id = str(row.get("id") or row.get("_id") or f"sample_{idx}")
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()
        q_type = str(row.get("type", ""))

        samples.append(
            {
                "id": sample_id,
                "question": question,
                "answer": answer,
                "type": q_type,
            }
        )

        for paragraph in _extract_paragraphs(row.get("context")):
            if paragraph not in seen_docs:
                seen_docs.add(paragraph)
                corpus_docs.append(paragraph)

    retriever = BM25Retriever(corpus_docs)
    return samples, retriever
