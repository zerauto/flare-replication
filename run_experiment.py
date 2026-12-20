"""Main experiment runner (v2) for FLARE-direct replication on 2WikiMultihopQA."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd
import torch
from tqdm import tqdm

from data_loader import load_2wikimultihopqa
from flare_engine import FLAREEngine
from metrics import evaluate_prediction


ALL_METHODS = ["no_retrieval", "single_rag", "flare_direct", "flare_no_mask"]
REQUIRED_V2_COLUMNS = {"hit_step_limit", "used_forced_finalize", "queries_log"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FLARE-direct v2 replication experiments on 2WikiMultihopQA."
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=30,
        help="Number of 2WikiMultihopQA questions to evaluate (default: 30).",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="results_v2.csv",
        help="Path to save/resume CSV results (default: results_v2.csv).",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Hugging Face model ID (default: Qwen/Qwen2.5-7B-Instruct).",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="framolfese/2WikiMultihopQA",
        help="Hugging Face 2WikiMultihopQA dataset ID.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        help="Dataset split to load (default: validation).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling questions (default: 42).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=4,
        help="Number of BM25 passages to retrieve (default: 4).",
    )
    parser.add_argument(
        "--theta",
        type=float,
        default=0.2,
        help="FLARE retrieval trigger threshold on min token prob (default: 0.2).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.4,
        help="FLARE token masking threshold for query construction (default: 0.4).",
    )
    parser.add_argument(
        "--max_retrievals",
        type=int,
        default=6,
        help="Maximum retrieval triggers per question for FLARE (default: 6).",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=12,
        help="Maximum sentence generation steps per question for FLARE (default: 12).",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=5,
        help="Auto-save checkpoint every N questions (default: 5).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=ALL_METHODS,
        choices=ALL_METHODS,
        help="Experimental methods to run.",
    )
    return parser.parse_args()


def load_checkpoint(output_path: Path) -> Tuple[List[Dict[str, object]], Set[Tuple[str, str]]]:
    """Load existing v2 results CSV for checkpoint resume, preventing v1/v2 schema mixing."""
    if not output_path.exists() or output_path.stat().st_size == 0:
        return [], set()

    df = pd.read_csv(output_path, dtype={"sample_id": str, "method": str})
    missing_cols = REQUIRED_V2_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Refusing to resume from '{output_path}': missing v2 columns {sorted(missing_cols)}. "
            "Please specify a separate v2 output file (e.g., --output_path results_v2.csv) "
            "to avoid mixing v1 and v2 experiments."
        )

    records = df.to_dict(orient="records")
    completed = {
        (str(row["sample_id"]), str(row["method"]))
        for row in records
        if "sample_id" in row and "method" in row
    }
    return records, completed


def save_checkpoint(records: List[Dict[str, object]], output_path: Path) -> None:
    """Atomically save results to CSV to prevent corruption on Colab disconnects."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    pd.DataFrame(records).to_csv(tmp_path, index=False, encoding="utf-8-sig")
    os.replace(tmp_path, output_path)


def print_summary(records: List[Dict[str, object]], elapsed_sec: float) -> None:
    """Print aggregated metrics grouped by method."""
    if not records:
        print("No results to summarize.")
        return

    df = pd.DataFrame(records)
    summary = (
        df.groupby("method", sort=False)
        .agg(
            count=("sample_id", "count"),
            em=("em", "mean"),
            f1=("f1", "mean"),
            latency_sec=("latency_sec", "mean"),
            generated_tokens=("generated_tokens", "mean"),
            num_retrievals=("num_retrievals", "mean"),
            hit_step_limit_rate=("hit_step_limit", "mean"),
            forced_finalize_rate=("used_forced_finalize", "mean"),
        )
        .reset_index()
    )
    print("\n=== Experiment Summary (v2) ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nTotal wall-clock time: {elapsed_sec:.1f}s ({elapsed_sec / 60:.2f} min)")


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_path)
    run_start = time.perf_counter()

    print(
        f"[1/3] Loading 2WikiMultihopQA ({args.num_samples} samples, seed={args.seed}) "
        "and building BM25 corpus..."
    )
    samples, retriever = load_2wikimultihopqa(
        num_samples=args.num_samples,
        split=args.split,
        seed=args.seed,
        dataset_name=args.dataset_name,
    )
    print(f"Loaded {len(samples)} questions and indexed {len(retriever)} passages.")

    records, completed = load_checkpoint(output_path)
    if completed:
        print(
            f"[Resume] Found {len(completed)} completed (sample_id, method) entries "
            f"in {output_path}."
        )

    print(f"[2/3] Loading model {args.model_name} (torch.float16, device_map='auto')...")
    engine = FLAREEngine(
        model_name=args.model_name,
        dtype=torch.float16,
        device_map="auto",
    )

    print(
        f"[3/3] Running methods: {args.methods} | "
        f"theta={args.theta}, beta={args.beta}, top_k={args.top_k}, "
        f"max_steps={args.max_steps}, max_retrievals={args.max_retrievals}"
    )
    questions_since_save = 0
    unsaved_changes = False

    try:
        for q_idx, sample in enumerate(tqdm(samples, desc="Questions"), start=1):
            sample_id = str(sample["id"])
            question = sample["question"]
            gold_answer = sample["answer"]
            q_type = sample.get("type", "")
            ran_any = False

            for method in args.methods:
                if (sample_id, method) in completed:
                    continue

                gen = engine.run_method(
                    method=method,
                    question=question,
                    retriever=retriever,
                    theta=args.theta,
                    beta=args.beta,
                    top_k=args.top_k,
                    max_retrievals=args.max_retrievals,
                    max_steps=args.max_steps,
                )
                scores = evaluate_prediction(gen.prediction, gold_answer)

                records.append(
                    {
                        "sample_id": sample_id,
                        "question_index": q_idx,
                        "question_type": q_type,
                        "method": method,
                        "question": question,
                        "gold_answer": gold_answer,
                        "extracted_answer": scores["extracted_answer"],
                        "raw_prediction": gen.prediction,
                        "em": scores["em"],
                        "f1": scores["f1"],
                        "latency_sec": round(gen.latency_sec, 4),
                        "generated_tokens": gen.generated_tokens,
                        "num_retrievals": gen.num_retrievals,
                        "hit_step_limit": bool(gen.hit_step_limit),
                        "used_forced_finalize": bool(gen.used_forced_finalize),
                        "queries_log": gen.queries_log_json(),
                    }
                )
                completed.add((sample_id, method))
                ran_any = True
                unsaved_changes = True

            if ran_any:
                questions_since_save += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if questions_since_save >= args.save_every:
                save_checkpoint(records, output_path)
                tqdm.write(
                    f"[Checkpoint] Saved {len(records)} rows to {output_path} "
                    f"(completed question {q_idx}/{len(samples)})."
                )
                questions_since_save = 0
                unsaved_changes = False
    except KeyboardInterrupt:
        print("\nInterrupted by user; saving progress...")
    finally:
        if unsaved_changes and records:
            save_checkpoint(records, output_path)
            print(f"[Checkpoint] Final save: {len(records)} rows -> {output_path}")

    print_summary(records, elapsed_sec=time.perf_counter() - run_start)


if __name__ == "__main__":
    main()
