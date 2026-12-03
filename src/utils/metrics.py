"""Evaluation metrics matching DualRisk paper Equations (33)-(40)."""

from typing import Dict
import numpy as np


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute all 6 paper evaluation metrics (Eqs. 33-40):
      - MAE, MSE, R2, EVS
      - Recall (Eq. 39) and Precision (Eq. 40) using top-N^{+,i} ranking threshold.

    Args:
        y_true: Ground-truth risk array of shape (N_t, N_v).
        y_pred: Predicted risk array of shape (N_t, N_v).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    assert y_true.shape == y_pred.shape and y_true.ndim == 2

    diff = y_true - y_pred
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))

    y_mean = float(np.mean(y_true))
    ss_tot = float(np.sum((y_true - y_mean) ** 2))
    ss_res = float(np.sum(diff ** 2))
    delta = float(np.mean(diff))
    ss_evs = float(np.sum((diff - delta) ** 2))

    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    evs = 1.0 - (ss_evs / ss_tot) if ss_tot > 0 else 0.0

    n_t, n_v = y_true.shape
    recalls = []
    precisions = []
    for i in range(n_t):
        pos_mask = y_true[i] > 0
        n_pos = int(np.sum(pos_mask))
        if n_pos == 0:
            # No positive accident regions in this slot; skip undefined 0/0 slot
            continue
        # N^{+,i}-th largest predicted value in Y_hat_i
        sorted_desc = np.sort(y_pred[i])[::-1]
        thresh = sorted_desc[n_pos - 1]

        tp = float(np.sum((y_pred[i] >= thresh) & pos_mask))
        recalls.append(tp / n_pos)

        n_neg = n_v - n_pos
        if n_neg > 0:
            tn = float(np.sum((y_pred[i] < thresh) & (~pos_mask)))
            precisions.append(tn / n_neg)

    recall = float(np.mean(recalls)) * 100.0 if recalls else 0.0
    precision = float(np.mean(precisions)) * 100.0 if precisions else 0.0

    return {
        "MAE": mae,
        "MSE": mse,
        "R2": r2,
        "EVS": evs,
        "Recall": recall,
        "Precision": precision,
        "num_active_slots": len(recalls),
        "num_total_slots": n_t,
    }

