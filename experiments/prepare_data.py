#!/usr/bin/env python3
"""Download and verify all datasets required for AdaMem experiments.

Usage:
    python experiments/prepare_data.py --output_dir data/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def check_fineweb(output_dir: Path) -> None:
    """Verify FineWeb sample-10BT streaming works (do not download all)."""
    print("\n" + "=" * 60)
    print("[1/4] FineWeb sample-10BT (streaming check)")
    print("=" * 60)

    from datasets import load_dataset

    ds = load_dataset(
        "HuggingFaceFW/fineweb",
        name="sample-10BT",
        split="train",
        streaming=True,
            )

    # Fetch a small number of examples to verify streaming works
    n_preview = 5
    examples = []
    for i, ex in enumerate(ds):
        if i >= n_preview:
            break
        examples.append(ex)

    print(f"  Streaming OK -- fetched {len(examples)} preview examples")
    if examples:
        fields = list(examples[0].keys())
        print(f"  Fields: {fields}")
        text_lens = [len(ex.get("text", "")) for ex in examples]
        print(f"  Sample text lengths (chars): {text_lens}")
    print("  Status: PASS")


def check_longbench(output_dir: Path) -> None:
    """Download and inspect zai-org/LongBench (test split)."""
    print("\n" + "=" * 60)
    print("[2/4] zai-org/LongBench (test split)")
    print("=" * 60)

    from datasets import load_dataset, get_dataset_config_names

    # LongBench has multiple configs (subtasks)
    configs = get_dataset_config_names("zai-org/LongBench", trust_remote_code=True)
    print(f"  Available configs ({len(configs)}): {configs[:10]}{'...' if len(configs) > 10 else ''}")

    total_examples = 0
    for cfg_name in configs[:3]:  # Preview first 3 subtasks
        ds = load_dataset(
            "zai-org/LongBench",
            name=cfg_name,
            split="test",
                        cache_dir=str(output_dir / "hf_cache"),
        )
        total_examples += len(ds)
        fields = list(ds[0].keys()) if len(ds) > 0 else []
        print(f"  [{cfg_name}] {len(ds)} examples, fields: {fields}")

    print(f"  Total examples (first 3 configs): {total_examples}")
    print("  Status: PASS")


def check_hotpotqa(output_dir: Path) -> None:
    """Download and inspect hotpot_qa (validation split, distractor setting)."""
    print("\n" + "=" * 60)
    print("[3/4] hotpot_qa (validation, distractor)")
    print("=" * 60)

    from datasets import load_dataset

    ds = load_dataset(
        "hotpot_qa",
        name="distractor",
        split="validation",
                cache_dir=str(output_dir / "hf_cache"),
    )

    print(f"  Size: {len(ds)} examples")
    if len(ds) > 0:
        fields = list(ds[0].keys())
        print(f"  Fields: {fields}")
        sample = ds[0]
        print(f"  Sample question: {sample.get('question', '')[:100]}...")
        print(f"  Sample answer: {sample.get('answer', '')[:100]}")
        ctx = sample.get("context", {})
        n_passages = len(ctx.get("title", []))
        print(f"  Sample context passages: {n_passages}")
    print("  Status: PASS")


def check_narrativeqa(output_dir: Path) -> None:
    """Download and inspect narrativeqa (test split)."""
    print("\n" + "=" * 60)
    print("[4/4] narrativeqa (test split)")
    print("=" * 60)

    from datasets import load_dataset

    ds = load_dataset(
        "narrativeqa",
        split="test",
                cache_dir=str(output_dir / "hf_cache"),
    )

    print(f"  Size: {len(ds)} examples")
    if len(ds) > 0:
        fields = list(ds[0].keys())
        print(f"  Fields: {fields}")
        sample = ds[0]
        doc = sample.get("document", {})
        summary = doc.get("summary", {}).get("text", "") if isinstance(doc, dict) else ""
        print(f"  Sample summary length (chars): {len(summary)}")
        question = sample.get("question", {})
        q_text = question.get("text", "") if isinstance(question, dict) else str(question)
        print(f"  Sample question: {q_text[:100]}")
        answers = sample.get("answers", [])
        if answers and isinstance(answers[0], dict):
            print(f"  Sample answer: {answers[0].get('text', '')[:100]}")
    print("  Status: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and verify datasets for AdaMem experiments."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/",
        help="Directory for dataset caches (default: data/)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("AdaMem Data Preparation")
    print(f"Cache directory: {output_dir.resolve()}")

    results: dict[str, bool] = {}

    for name, fn in [
        ("FineWeb", check_fineweb),
        ("LongBench", check_longbench),
        ("HotpotQA", check_hotpotqa),
        ("NarrativeQA", check_narrativeqa),
    ]:
        try:
            fn(output_dir)
            results[name] = True
        except Exception as e:
            print(f"  Status: FAIL -- {e}")
            results[name] = False

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for name, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  {name:20s} {status}")

    if not all(results.values()):
        print("\nSome datasets failed. Check errors above.")
        sys.exit(1)
    else:
        print("\nAll datasets verified successfully.")


if __name__ == "__main__":
    main()
