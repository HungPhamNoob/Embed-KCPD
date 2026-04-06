"""
run.py
=======================================================================
Full reproduction experiment script for the paper:

"Unsupervised Text Segmentation via Kernel Change-Point Detection
on Sentence Embeddings" (Jia & Diaz-Rodriguez, arXiv:2601.18788)

This script runs paper-style sweeps with list-based CLI arguments.

Usage:
    uv sync
    uv run python scripts/run.py
    uv run python scripts/run.py --datasets choi wiki50 --models sbert mpnet roberta text-embedding-3-small --kernels cosine rbf --Cs 0.088 0.06
"""

import argparse
import pandas as pd
import os
import sys
from itertools import product
from pathlib import Path
from tqdm import tqdm
import numpy as np

# Make direct execution from scripts/ resolve the project root package layout.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import from our modular src package
from src.dataset import ChoiDataset, Wiki50Dataset
from src.embedding import DEFAULT_MODEL_NAMES, EmbedKCPD, resolve_model_spec
from src.evaluate import evaluate_segmentation


def get_group_name(avg_seg_len: float) -> str:
    """
    Map average segment length to the exact group used in Table 1 of the paper.
    
    Paper groups:
        3-5, 6-8, 9-11, and 3-11 (all remaining)
    """
    if avg_seg_len <= 5.0:
        return "3-5"
    elif avg_seg_len <= 8.0:
        return "6-8"
    elif avg_seg_len <= 11.0:
        return "9-11"
    else:
        return "3-11"


def _resolve_dataset_path(dataset_name: str, data_path: str | None) -> str:
    if data_path:
        return data_path

    if dataset_name == "choi":
        return "data/raw_data/choi_dataset.json"
    return "data/raw_data/wiki50_dataset/"


def _broadcast_or_validate(values: list, target_length: int, name: str) -> list:
    if target_length <= 0:
        return []

    if len(values) == 1 and target_length > 1:
        return values * target_length

    if len(values) != target_length:
        raise ValueError(
            f"{name} must contain either 1 value or exactly {target_length} values; got {len(values)}."
        )

    return values


def _build_dataset_specs(
    datasets: list[str],
    data_paths: list[str] | None,
    num_docs: list[int] | None,
) -> list[dict[str, object]]:
    datasets = datasets or ["choi", "wiki50"]

    if data_paths is None:
        resolved_data_paths = [_resolve_dataset_path(dataset_name, None) for dataset_name in datasets]
    else:
        resolved_data_paths = _broadcast_or_validate(list(data_paths), len(datasets), "data_paths")

    if num_docs is None:
        resolved_num_docs = [700 if dataset_name == "choi" else 50 for dataset_name in datasets]
    else:
        resolved_num_docs = _broadcast_or_validate(list(num_docs), len(datasets), "num_docs")

    return [
        {
            "dataset_name": dataset_name,
            "data_path": data_path,
            "num_docs": num_doc,
        }
        for dataset_name, data_path, num_doc in zip(datasets, resolved_data_paths, resolved_num_docs)
    ]


def _build_experiment_specs(
    models: list[str],
    kernels: list[str],
    Cs: list[float],
    min_sizes: list[int],
) -> list[dict[str, object]]:
    models = models or DEFAULT_MODEL_NAMES
    kernels = kernels or ["cosine", "rbf"]
    Cs = Cs or [0.088, 0.06]
    min_sizes = min_sizes or [2]

    if len(kernels) != len(Cs):
        if len(kernels) == 1:
            kernels = kernels * len(Cs)
        elif len(Cs) == 1:
            Cs = Cs * len(kernels)
        else:
            raise ValueError(
                f"kernels and Cs must have the same length or one of them must contain a single value; got {len(kernels)} and {len(Cs)}."
            )

    kernel_specs = _broadcast_or_validate(list(min_sizes), len(kernels), "min_sizes")

    kernel_configs = [
        {
            "kernel": kernel,
            "C": C,
            "min_size": min_size,
        }
        for kernel, C, min_size in zip(kernels, Cs, kernel_specs)
    ]

    return [
        {
            "model_name": model_name,
            "model_label": resolve_model_spec(model_name)["label"],
            "model_id": resolve_model_spec(model_name)["model_id"],
            "kernel": kernel_config["kernel"],
            "C": kernel_config["C"],
            "min_size": kernel_config["min_size"],
        }
        for model_name, kernel_config in product(models, kernel_configs)
    ]


def _run_single_evaluation(
    dataset_name: str,
    data_path: str,
    model_name: str,
    kernel: str,
    C: float,
    num_docs: int,
    min_size: int,
) -> None:
    if dataset_name == "choi":
        dataset = ChoiDataset(data_path)
    else:
        dataset = Wiki50Dataset(data_path)

    kcpd = EmbedKCPD(model_name=model_name, kernel=kernel, C=C, min_size=min_size)
    total_docs = len(dataset) if num_docs <= 0 else min(num_docs, len(dataset))

    results = []
    print(f"Evaluating on first {total_docs} documents...\n")

    for i in tqdm(range(total_docs), desc="Processing documents"):
        doc = dataset[i]
        change_points, _ = kcpd.segment(doc["sentences"])
        pred_cp = [cp for cp in change_points if cp < len(doc["sentences"])]

        metrics = evaluate_segmentation(
            doc["true_change_points"],
            pred_cp,
            doc["window_size"],
            doc["num_sentences"],
        )

        results.append(metrics)

    avg_pk = np.mean([item["Pk"] for item in results])
    avg_wd = np.mean([item["WindowDiff"] for item in results])

    print(f"\n{'='*80}")
    print("FINAL EVALUATION SUMMARY")
    print(f"{'='*80}")
    print(f"Dataset                  : {dataset_name.upper()}")
    print(f"Documents evaluated      : {total_docs}")
    print(f"Model                    : {model_name}")
    print(f"Kernel                   : {kernel}")
    print(f"Penalty coefficient (C)  : {C}")
    print(f"Average Pk               : {avg_pk:.4f} ↓ (lower is better)")
    print(f"Average WindowDiff       : {avg_wd:.4f} ↓ (lower is better)")
    print("=" * 80)


def _model_is_available(model_name: str) -> bool:
    if resolve_model_spec(model_name)["backend"] != "openai":
        return True

    return bool(os.getenv("OPENAI_API_KEY"))


def run_experiments(
    datasets: list[str] | None = None,
    data_paths: list[str] | None = None,
    num_docs: list[int] | None = None,
    models: list[str] | None = None,
    kernels: list[str] | None = None,
    Cs: list[float] | None = None,
    min_sizes: list[int] | None = None,
) -> None:
    """
    Execute a configurable paper-style sweep across datasets, models, kernels, and penalties.

    This function:
        1. Loads Choi and/or Wiki-50 datasets
        2. Sweeps the requested model/kernel/C/min_size combinations
        3. Computes Pk and WindowDiff for every document
        4. Generates markdown tables for Choi and Wiki-50 when available
        5. Saves full results as CSV for reproducibility
    """
    print("🚀 Starting full Embed-KCPD reproduction experiment (matching paper Tables 1 & 2)\n")

    dataset_specs = _build_dataset_specs(datasets or ["choi", "wiki50"], data_paths, num_docs)
    experiment_specs = _build_experiment_specs(
        models or DEFAULT_MODEL_NAMES,
        kernels or ["cosine", "rbf"],
        Cs or [0.088, 0.06],
        min_sizes or [2],
    )

    all_results = []

    for dataset_spec in dataset_specs:
        dataset_name = dataset_spec["dataset_name"]
        data_path = dataset_spec["data_path"]
        doc_limit = dataset_spec["num_docs"]

        dataset_label = "Choi" if dataset_name == "choi" else "Wiki50"
        dataset_cls = ChoiDataset if dataset_name == "choi" else Wiki50Dataset

        print(f"📊 Loading dataset: {dataset_label}")
        dataset = dataset_cls(data_path)

        for cfg in experiment_specs:
            model_name = cfg["model_name"]
            model_label = cfg["model_label"]
            model_id = cfg["model_id"]
            kernel = cfg["kernel"]
            C = cfg["C"]
            min_size = cfg["min_size"]

            print(f"   → Running: {model_label} | Kernel: {kernel} | C={C}")

            if not _model_is_available(model_name):
                print("   → Skipping: text-embedding-3-small requires OPENAI_API_KEY")
                continue

            kcpd = EmbedKCPD(model_name=model_name, kernel=kernel, C=C, min_size=min_size)

            for i in tqdm(range(min(doc_limit, len(dataset))), desc=f"  {dataset_label}"):
                doc = dataset[i]
                sentences = doc["sentences"]

                # Run Embed-KCPD segmentation
                change_points, _ = kcpd.segment(sentences)
                pred_cp = [cp for cp in change_points if cp < len(sentences)]

                # Evaluate using paper metrics
                metrics = evaluate_segmentation(
                    doc["true_change_points"],
                    pred_cp,
                    doc["window_size"],
                    doc["num_sentences"]
                )

                all_results.append({
                    "dataset": dataset_label,
                    "model": model_label,
                    "model_id": model_id,
                    "kernel": kernel,
                    "C": C,
                    "min_size": min_size,
                    "Pk": metrics["Pk"],
                    "WD": metrics["WindowDiff"],
                    "avg_seg_len": doc["avg_seg_len"],
                    "group": get_group_name(doc["avg_seg_len"]) if dataset_label == "Choi" else "Wiki50"
                })

    if not all_results:
        raise RuntimeError("No experiment results were produced. Check your dataset/model configuration and API credentials.")

    # ==================== CREATE PAPER-STYLE TABLES ====================
    df = pd.DataFrame(all_results)

    if (df["dataset"] == "Choi").any():
        choi_mask = df["group"].isin(["3-5", "6-8", "9-11", "3-11"])
        table1 = (
            df[choi_mask]
            .groupby(["model", "kernel", "group"])[["Pk", "WD"]]
            .mean()
            .round(4)
            .unstack(level="group")
            .reindex(columns=pd.MultiIndex.from_product([["Pk", "WD"], ["3-5", "6-8", "9-11", "3-11"]]))
        )

        print("\n" + "=" * 100)
        print("TABLE 1 – CHOI DATASET (exact reproduction of paper Table 1)")
        print("=" * 100)
        print(table1.to_markdown())

    if (df["dataset"] == "Wiki50").any():
        table2 = (
            df[df["dataset"] == "Wiki50"]
            .groupby(["model", "kernel"])[["Pk", "WD"]]
            .mean()
            .round(4)
        )

        print("\n" + "=" * 100)
        print("TABLE 2 – WIKI-50 DATASET (exact reproduction of paper Table 2)")
        print("=" * 100)
        print(table2.to_markdown())

    # Save results for reproducibility
    Path("results").mkdir(exist_ok=True)
    if (df["dataset"] == "Choi").any():
        table1.to_csv("results/table1_choi.csv")
    if (df["dataset"] == "Wiki50").any():
        table2.to_csv("results/table2_wiki50.csv")
    df.to_csv("results/full_results.csv", index=False)

    print("\n✅ Experiment completed successfully!")
    print("   Results saved to:")
    if (df["dataset"] == "Choi").any():
        print("     • results/table1_choi.csv")
    if (df["dataset"] == "Wiki50").any():
        print("     • results/table2_wiki50.csv")
    print("     • results/full_results.csv")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Embed-KCPD reproduction experiments with list-based configuration sweeps",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--datasets",
        "--dataset",
        dest="datasets",
        nargs="+",
        choices=["choi", "wiki50"],
        default=None,
        help="Datasets to evaluate; values are processed as a list",
    )
    parser.add_argument(
        "--data_paths",
        "--data_path",
        dest="data_paths",
        nargs="+",
        type=str,
        default=None,
        help="Dataset paths as a list aligned with --datasets",
    )
    parser.add_argument(
        "--models",
        "--model",
        dest="models",
        nargs="+",
        type=str,
        default=["sbert", "mpnet", "roberta", "text-embedding-3-small"],
        help="Sentence embedding models as a list (aliases: sbert, mpnet, roberta, text-embedding-3-small)",
    )
    parser.add_argument(
        "--kernels",
        "--kernel",
        dest="kernels",
        nargs="+",
        type=str,
        choices=["cosine", "rbf"],
        default=None,
        help="Kernel values as a list",
    )
    parser.add_argument(
        "--Cs",
        "--C",
        dest="Cs",
        nargs="+",
        type=float,
        default=None,
        help="Penalty coefficients as a list aligned with --kernels",
    )
    parser.add_argument(
        "--min_sizes",
        "--min_size",
        dest="min_sizes",
        nargs="+",
        type=int,
        default=None,
        help="Minimum segment lengths as a list aligned with --kernels; use --num_docs for dataset document limits",
    )
    parser.add_argument(
        "--num_docs",
        type=int,
        nargs="+",
        default=None,
        help="Document limits as a list aligned with --datasets",
    )

    args = parser.parse_args()

    run_experiments(
        datasets=args.datasets,
        data_paths=args.data_paths,
        num_docs=args.num_docs,
        models=args.models,
        kernels=args.kernels,
        Cs=args.Cs,
        min_sizes=args.min_sizes,
    )


if __name__ == "__main__":
    main()