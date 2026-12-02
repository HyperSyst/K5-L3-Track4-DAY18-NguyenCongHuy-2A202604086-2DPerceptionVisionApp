"""Metrics for ordered six-slot predictions and full-tray decisions."""

import numpy as np


def summarize(labels, predicted):
    counts = labels.sum(axis=1)
    estimated = predicted.sum(axis=1)
    needs_refill = counts < labels.shape[1]
    warned = estimated < labels.shape[1]
    errors = np.abs(counts - estimated)
    return {
        "images": len(counts),
        "absolute_error_sum": int(errors.sum()),
        "mae": float(errors.mean()),
        "exact_count": int((errors == 0).sum()),
        "exact_count_rate": float((errors == 0).mean()),
        "slot_accuracy": float((labels == predicted).mean()),
        "false_positive_slots": int(((labels == 0) & predicted).sum()),
        "false_negative_slots": int(((labels == 1) & ~predicted).sum()),
        "refill_tp": int((needs_refill & warned).sum()),
        "refill_fp": int((~needs_refill & warned).sum()),
        "refill_fn": int((needs_refill & ~warned).sum()),
        "refill_tn": int((~needs_refill & ~warned).sum()),
    }
