"""PyTorch Dataset and chronological split builder with leakage-free Min-Max scaling."""

from typing import Dict, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset


class SpatiotemporalRiskDataset(Dataset):
    """Sliding-window dataset returning (X_{t-L:t}, tod_t, dow_t, Y_t, N_t)."""

    def __init__(
        self,
        x_norm: np.ndarray,
        y: np.ndarray,
        n_counts: np.ndarray,
        tod: np.ndarray,
        dow: np.ndarray,
        indices: np.ndarray,
        seq_len: int = 12,
    ):
        self.x_norm = x_norm
        self.y = y
        self.n_counts = n_counts
        self.tod = tod
        self.dow = dow
        self.indices = indices
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        t = int(self.indices[idx])
        x_win = torch.from_numpy(self.x_norm[t - self.seq_len : t])  # (L, N_v, H_f)
        tod_t = torch.tensor(self.tod[t], dtype=torch.long)
        dow_t = torch.tensor(self.dow[t], dtype=torch.long)
        y_t = torch.from_numpy(self.y[t])  # (N_v,)
        n_t = torch.from_numpy(self.n_counts[t])  # (N_v,)
        return x_win, tod_t, dow_t, y_t, n_t


def load_dataset_splits(
    npz_path: str,
    seq_len: int = 12,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
) -> Tuple[
    SpatiotemporalRiskDataset,
    SpatiotemporalRiskDataset,
    SpatiotemporalRiskDataset,
    torch.Tensor,
    Dict,
]:
    """
    Load processed .npz, perform strict chronological 70/10/20 split,
    fit Min-Max scaler strictly on training split [0:train_end], and return datasets + adj_norm.
    """
    data = np.load(npz_path)
    x = data["X"].astype(np.float32)  # (N_t, N_v, H_f)
    y = data["Y"].astype(np.float32)  # (N_t, N_v)
    n_counts = data["N"].astype(np.int32)  # (N_t, N_v)
    adj_norm = torch.from_numpy(data["adj_norm"].astype(np.float32))
    tod = data["tod"].astype(np.int64)
    dow = data["dow"].astype(np.int64)

    n_t, n_v, h_f = x.shape
    train_end = int(n_t * train_ratio)
    val_end = int(n_t * (train_ratio + val_ratio))

    # Strict Min-Max fit on training time steps only (no val/test leakage)
    x_train_raw = x[:train_end].reshape(-1, h_f)
    x_min = x_train_raw.min(axis=0)
    x_max = x_train_raw.max(axis=0)
    denom = np.where((x_max - x_min) > 1e-8, x_max - x_min, 1.0)
    x_norm = (x - x_min[None, None, :]) / denom[None, None, :]
    x_norm = x_norm.astype(np.float32)

    train_idx = np.arange(seq_len, train_end, dtype=np.int64)
    val_idx = np.arange(train_end, val_end, dtype=np.int64)
    test_idx = np.arange(val_end, n_t, dtype=np.int64)

    ds_train = SpatiotemporalRiskDataset(x_norm, y, n_counts, tod, dow, train_idx, seq_len)
    ds_val = SpatiotemporalRiskDataset(x_norm, y, n_counts, tod, dow, val_idx, seq_len)
    ds_test = SpatiotemporalRiskDataset(x_norm, y, n_counts, tod, dow, test_idx, seq_len)

    meta = {
        "num_nodes": n_v,
        "in_features": h_f,
        "num_slots": n_t,
        "train_samples": len(train_idx),
        "val_samples": len(val_idx),
        "test_samples": len(test_idx),
        "x_min": x_min,
        "x_max": x_max,
    }
    return ds_train, ds_val, ds_test, adj_norm, meta

