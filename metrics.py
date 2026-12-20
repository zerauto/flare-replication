"""Evaluation metrics (Exact Match and token-level F1) for 2WikiMultihopQA."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Dict


_ANSWER_PATTERNS = [
    re.compile(r"(?:so\s+)?the\s+final\s+answer\s+is\s*[:\-]?\s*(.+)", re.IGNORECASE),
    re.compile(r"(?:so\s+)?the\s+answer\s+is\s*[:\-]?\s*(.+)", re.IGNORECASE),
    re.compile(r"final\s+answer\s*[:\-]\s*(.+)", re.IGNORECASE),
    re.compile(r"answer\s*[:\-]\s*(.+)", re.IGNORECASE),
]


def extract_final_answer(text: str) -> str:
    """Extract the concise final answer from a model's full response."""
    if not text:
        return ""

    cleaned = text.strip()
    for pattern in _ANSWER_PATTERNS:
        matches = pattern.findall(cleaned)
        if matches:
            candidate = matches[-1].strip()
            # Keep only the first line of the extracted answer
            candidate = candidate.splitlines()[0].strip()
            # Strip trailing sentence period / quotes
            candidate = candidate.strip(" \"'`")
            candidate = re.sub(r"[.!?]+$", "", candidate).strip()
            if candidate:
                return candidate

    # Fallback: use the last non-empty line/sentence
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return ""
    last_line = lines[-1]
    return re.sub(r"[.!?]+$", "", last_line).strip(" \"'`")


def normalize_answer(text: str) -> str:
    """Lowercase and remove punctuation, articles, and extra whitespace."""
    if not text:
        return ""

    text = text.lower()
    # Remove punctuation
    exclude = set(string.punctuation)
    text = "".join(ch for ch in text if ch not in exclude)
    # Remove English articles
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    # Collapse whitespace
    text = " ".join(text.split())
    return text


def compute_em(prediction: str, ground_truth: str) -> float:
    """Compute Exact Match (1.0 or 0.0) after standard QA normalization."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score after standard QA normalization."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def evaluate_prediction(raw_prediction: str, ground_truth: str) -> Dict[str, object]:
    """Extract the final answer and compute EM and F1 against ground truth."""
    extracted = extract_final_answer(raw_prediction)
    return {
        "extracted_answer": extracted,
        "em": compute_em(extracted, ground_truth),
        "f1": compute_f1(extracted, ground_truth),
    }
