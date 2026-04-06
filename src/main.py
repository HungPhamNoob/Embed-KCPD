"""
main.py
=======================================================================
Entry point for running Embed-KCPD evaluation pipeline.

This script:
    1. Loads Choi or Wiki-50 dataset (via dataset.py)
    2. Runs Embed-KCPD segmentation (via embedding.py)
    3. Computes Pk and WindowDiff metrics (via evaluate.py)
    4. Prints comprehensive results and summary statistics

Supports command-line arguments for easy experimentation.

Reference:
    Jia & Diaz-Rodriguez (2026) - "Unsupervised Text Segmentation via
    Kernel Change-Point Detection on Sentence Embeddings"
"""

import argparse
import sys
from typing import Any, Dict
from pathlib import Path
import numpy as np
from tqdm import tqdm

# Make direct execution of src/main.py resolve imports from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import ChoiDataset, Wiki50Dataset
from src.embedding import EmbedKCPD
from src.evaluate import evaluate_segmentation


def run_evaluation(
    dataset_name: str,
    data_path: str,
    model_name: str = "all-mpnet-base-v2",
    kernel: str = "cosine",
    C: float = 0.088,
    num_docs: int = 50,
    min_size: int = 2
) -> Dict[str, Any]:
    """
    Run full Embed-KCPD evaluation on a chosen dataset.

    Args:
        dataset_name: 'choi' or 'wiki50'
        data_path: path to JSON file or directory
        model_name: sentence-transformer model
        kernel: 'cosine' or 'rbf'
        C: penalty coefficient for β_T
        num_docs: number of documents to evaluate (for speed)
        min_size: minimum segment length for PELT

    Returns:
        Dictionary with average metrics and per-document results
    """
    print(f"\n{'='*80}")
    print(f"STARTING EMBED-KCPD EVALUATION ON {dataset_name.upper()}")
    print(f"{'='*80}\n")

    # 1. Load dataset
    if dataset_name.lower() == "choi":
        dataset = ChoiDataset(data_path)
    else:
        dataset = Wiki50Dataset(data_path)

    # 2. Initialize Embed-KCPD
    kcpd = EmbedKCPD(
        model_name=model_name,
        kernel=kernel,
        C=C,
        min_size=min_size
    )

    results = []
    total_docs = min(num_docs, len(dataset))

    print(f"Evaluating on first {total_docs} documents...\n")

    for i in tqdm(range(total_docs), desc="Processing documents"):
        doc = dataset[i]

        # Run segmentation
        change_points, _ = kcpd.segment(doc['sentences'])

        # Remove the last boundary (T) as it's always there
        pred_cp = [cp for cp in change_points if cp < len(doc['sentences'])]

        # Evaluate
        metrics = evaluate_segmentation(
            doc['true_change_points'],
            pred_cp,
            doc['window_size'],
            doc['num_sentences']
        )

        results.append({
            'doc_id': doc['doc_id'],
            'num_sentences': doc['num_sentences'],
            'true_segments': doc['num_true_segments'],
            'Pk': metrics['Pk'],
            'WindowDiff': metrics['WindowDiff']
        })

    # 3. Compute averages
    avg_pk = np.mean([r['Pk'] for r in results])
    avg_wd = np.mean([r['WindowDiff'] for r in results])

    # 4. Print summary
    print(f"\n{'='*80}")
    print("FINAL EVALUATION SUMMARY")
    print(f"{'='*80}")
    print(f"Dataset                  : {dataset_name.upper()}")
    print(f"Documents evaluated      : {total_docs}")
    print(f"Model                    : {kcpd.model_label}")
    print(f"Kernel                   : {kernel}")
    print(f"Penalty coefficient (C)  : {C}")
    print(f"Average Pk               : {avg_pk:.4f} ↓ (lower is better)")
    print(f"Average WindowDiff       : {avg_wd:.4f} ↓ (lower is better)")
    print("=" * 80)

    return {
        'dataset': dataset_name,
        'num_docs': total_docs,
        'model': model_name,
        'kernel': kernel,
        'C': C,
        'avg_Pk': float(avg_pk),
        'avg_WindowDiff': float(avg_wd),
        'per_doc_results': results
    }


def main():
    """Main entry point with command-line argument parsing."""
    parser = argparse.ArgumentParser(
        description="Run Embed-KCPD evaluation on Choi or Wiki-50 dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--dataset', type=str, choices=['choi', 'wiki50'],
                        default='choi', help='Dataset to evaluate')
    parser.add_argument('--data_path', type=str,
                        default='data/raw_data/choi_dataset.json',
                        help='Path to JSON file (Choi) or directory (Wiki50)')
    parser.add_argument(
        '--model',
        type=str,
        default='mpnet',
        help='Sentence embedding model alias or model id (sbert, mpnet, roberta, text-embedding-3-small)',
    )
    parser.add_argument('--kernel', type=str, choices=['cosine', 'rbf'],
                        default='cosine', help='Kernel type')
    parser.add_argument('--C', type=float, default=0.088,
                        help='Penalty coefficient β_T = C * sqrt(T * log T)')
    parser.add_argument('--num_docs', type=int, default=200,
                        help='Number of documents to evaluate (set 0 for all)')
    parser.add_argument('--min_size', type=int, default=2,
                        help='Minimum segment length for PELT')

    args = parser.parse_args()

    # Auto-adjust default path for Wiki50
    if args.dataset == 'wiki50' and 'choi' in args.data_path:
        args.data_path = 'data/raw_data/wiki50_dataset/'

    run_evaluation(
        dataset_name=args.dataset,
        data_path=args.data_path,
        model_name=args.model,
        kernel=args.kernel,
        C=args.C,
        num_docs=args.num_docs if args.num_docs > 0 else 9999,
        min_size=args.min_size
    )


if __name__ == "__main__":
    main()