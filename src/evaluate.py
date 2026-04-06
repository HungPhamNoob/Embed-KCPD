"""
evaluate.py
=======================================================================
Evaluation module for Embed-KCPD.

Computes Pk and WindowDiff metrics exactly as used in the paper.
"""

import numpy as np
from typing import List


def _change_points_to_boundaries(change_points: List[int], num_sentences: int) -> np.ndarray:
    """Convert 1-based change-point positions into a binary boundary vector."""
    boundaries = np.zeros(max(0, num_sentences - 1), dtype=np.int8)

    for cp in sorted(set(change_points)):
        if 0 < cp < num_sentences:
            boundaries[cp - 1] = 1

    return boundaries


def compute_pk(true_cp: List[int], pred_cp: List[int], window_size: int, num_sentences: int) -> float:
    """
    Compute Pk metric (Beeferman et al., 1999).

    Lower is better.
    """
    if num_sentences <= 1:
        return 0.0

    window_size = max(1, min(window_size, num_sentences - 1))
    if num_sentences <= window_size:
        return 0.0

    true_boundaries = _change_points_to_boundaries(true_cp, num_sentences)
    pred_boundaries = _change_points_to_boundaries(pred_cp, num_sentences)

    errors = 0
    total = 0

    for start in range(num_sentences - window_size):
        true_same = not true_boundaries[start : start + window_size].any()
        pred_same = not pred_boundaries[start : start + window_size].any()
        errors += int(true_same != pred_same)
        total += 1

    return errors / total if total > 0 else 0.0


def compute_windowdiff(true_cp: List[int], pred_cp: List[int], window_size: int, num_sentences: int) -> float:
    """
    Compute WindowDiff metric (Pevzner & Hearst, 2002).

    Lower is better.
    """
    if num_sentences <= 1:
        return 0.0

    window_size = max(1, min(window_size, num_sentences - 1))
    if num_sentences <= window_size:
        return 0.0

    true_boundaries = _change_points_to_boundaries(true_cp, num_sentences)
    pred_boundaries = _change_points_to_boundaries(pred_cp, num_sentences)

    errors = 0
    total = 0

    for start in range(num_sentences - window_size):
        true_count = int(true_boundaries[start : start + window_size].sum())
        pred_count = int(pred_boundaries[start : start + window_size].sum())
        errors += abs(true_count - pred_count)
        total += 1

    return errors / total if total > 0 else 0.0


def evaluate_segmentation(true_cp: List[int], pred_cp: List[int], window_size: int, num_sentences: int) -> dict:
    """
    Compute both Pk and WindowDiff for a single document.
    """
    pk = compute_pk(true_cp, pred_cp, window_size, num_sentences)
    wd = compute_windowdiff(true_cp, pred_cp, window_size, num_sentences)

    return {
        'Pk': round(pk, 4),
        'WindowDiff': round(wd, 4)
    }