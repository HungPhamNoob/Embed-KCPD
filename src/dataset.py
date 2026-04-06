"""
dataset.py
=======================================================================
Dataset handlers for Choi and Wiki-50 benchmarks.

Provides clean access to sentences, ground-truth change points,
and evaluation parameters (window size for Pk and WindowDiff).

Reference:
    Jia & Diaz-Rodriguez (2026) - Choi Dataset
    Koshorek et al. (2018) - Wiki-50 Dataset
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any


class ChoiDataset:
    """
    Clean and efficient handler for the Choi text segmentation benchmark.

    Loads 922 synthetic documents where each document is formed by
    concatenating passages from different sources, creating clear topic boundaries.

    Reference:
        Jia, M., & Diaz-Rodriguez, J. (2026).
        "Unsupervised Text Segmentation via Kernel Change-Point Detection
        on Sentence Embeddings".
    """

    def __init__(self, json_path: str):
        """
        Initialize ChoiDataset.

        Args:
            json_path (str): Path to the Choi dataset JSON file.
        """
        self.json_path = json_path
        self.raw_data: List[Dict] = self._load_json()
        self.documents: List[Dict[str, Any]] = self._process_documents()

        print(f"✅ Successfully loaded Choi dataset with {len(self.documents)} documents.")

    def _load_json(self) -> List[Dict]:
        """Load the raw JSON dataset file."""
        with open(self.json_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _process_documents(self) -> List[Dict[str, Any]]:
        """Process each document: compute change points and evaluation parameters."""
        processed = []
        for idx, doc in enumerate(self.raw_data):
            sentences = doc['text']
            seg_lengths = doc['segment_length']
            true_cp = np.cumsum(seg_lengths)[:-1].tolist()
            avg_seg_len = float(np.mean(seg_lengths))
            window_size = max(1, int(avg_seg_len / 2))

            processed.append({
                'doc_id': idx,
                'sentences': sentences,
                'num_sentences': len(sentences),
                'true_change_points': true_cp,
                'avg_seg_len': avg_seg_len,
                'window_size': window_size,
                'num_true_segments': len(seg_lengths)
            })
        return processed

    def __len__(self) -> int:
        return len(self.documents)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.documents[idx]

    def print_statistics(self) -> None:
        """Print comprehensive dataset statistics."""
        self._print_stats("CHOI DATASET STATISTICS")

    def _print_stats(self, title: str) -> None:
        num_docs = len(self)
        total_sentences = sum(d['num_sentences'] for d in self.documents)
        avg_sentences = total_sentences / num_docs
        avg_segments = sum(d['num_true_segments'] for d in self.documents) / num_docs
        avg_seg_len = np.mean([d['avg_seg_len'] for d in self.documents])

        print("=" * 60)
        print(title)
        print("=" * 60)
        print(f"Number of documents          : {num_docs:,}")
        print(f"Total sentences              : {total_sentences:,}")
        print(f"Avg sentences per document   : {avg_sentences:.2f}")
        print(f"Avg segments per document    : {avg_segments:.2f}")
        print(f"Overall avg segment length   : {avg_seg_len:.2f}")
        print("=" * 60)


class Wiki50Dataset:
    """
    Clean handler for the Wiki-50 dataset (Wikipedia articles with section boundaries).

    Reference:
        Koshorek et al. (2018). "Text Segmentation as a Supervised Learning Task"
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.documents: List[Dict[str, Any]] = self._load_and_process_documents()

        if len(self.documents) == 0:
            print("⚠️  WARNING: No documents were loaded from Wiki-50 dataset!")
        else:
            print(f"✅ Successfully loaded Wiki-50 dataset with {len(self.documents)} documents.")

    def _load_and_process_documents(self) -> List[Dict[str, Any]]:
        processed = []
        files = sorted(self.data_dir.glob("*"))

        for file_path in files:
            if not file_path.is_file():
                continue

            with open(file_path, 'r', encoding='utf-8') as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]

            sentences = []
            true_change_points = []
            current_pos = 0

            for line in lines:
                if line.startswith("========"):
                    if current_pos > 0:
                        true_change_points.append(current_pos)
                else:
                    sentences.append(line)
                    current_pos += 1

            if not sentences:
                continue

            num_sentences = len(sentences)
            num_true_segments = len(true_change_points) + 1
            avg_seg_len = num_sentences / num_true_segments
            window_size = max(1, int(avg_seg_len / 2))

            processed.append({
                'doc_id': int(file_path.stem),
                'sentences': sentences,
                'num_sentences': num_sentences,
                'true_change_points': true_change_points,
                'avg_seg_len': float(avg_seg_len),
                'window_size': window_size,
                'num_true_segments': num_true_segments,
                'filename': file_path.name
            })

        return processed

    def __len__(self) -> int:
        return len(self.documents)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.documents[idx]

    def print_statistics(self) -> None:
        if len(self.documents) == 0:
            print("⚠️  Wiki-50 dataset is empty.")
            return
        self._print_stats("WIKI-50 DATASET STATISTICS")

    def _print_stats(self, title: str) -> None:
        num_docs = len(self)
        total_sentences = sum(d['num_sentences'] for d in self.documents)
        avg_sentences = total_sentences / num_docs
        avg_segments = sum(d['num_true_segments'] for d in self.documents) / num_docs
        avg_seg_len = np.mean([d['avg_seg_len'] for d in self.documents])

        print("=" * 60)
        print(title)
        print("=" * 60)
        print(f"Number of documents          : {num_docs:,}")
        print(f"Total sentences              : {total_sentences:,}")
        print(f"Avg sentences per document   : {avg_sentences:.2f}")
        print(f"Avg segments per document    : {avg_segments:.2f}")
        print(f"Overall avg segment length   : {avg_seg_len:.2f}")
        print("=" * 60)