"""Unit tests verifying DualRisk architecture, ZINB loss, metrics, and leakage-free splitting."""

import numpy as np
import torch

from src.data.dataset import load_dataset_splits
from src.data.geo_utils import build_road_adjacency_matrix
from src.losses.zinb import ZINBLoss
from src.models.dualrisk import DualRisk
from src.utils.metrics import compute_metrics


def test_model_and_zinb():
    torch.manual_seed(0)
    adj_conn = np.array([[0, 5, 0], [5, 0, 10], [0, 10, 0]], dtype=np.float32)
    adj, adj_norm = build_road_adjacency_matrix(adj_conn)
    assert adj.shape == (3, 3) and np.allclose(np.diag(adj), 0.0)
    assert np.allclose(adj_norm, adj_norm.T, atol=1e-6)

    model = DualRisk(
        num_nodes=3,
        in_features=10,
        seq_len=12,
        hidden_dim=16,
        num_blocks=4,
        num_heads=8,
        adj_norm=torch.from_numpy(adj_norm),
    )
    x = torch.randn(2, 12, 3, 10)
    tod = torch.tensor([8, 23])
    dow = torch.tensor([0, 6])
    y = torch.tensor([[0.0, 2.0, 0.0], [1.0, 0.0, 3.0]])

    out = model(x, tod, dow)
    assert out["y_hat"].shape == (2, 3)
    assert torch.all(out["pi"] > 0) and torch.all(out["pi"] < 1)
    assert torch.all(out["n"] > 0)
    assert torch.all(out["p"] > 0) and torch.all(out["p"] < 1)
    assert torch.all(out["s"] > 0) and torch.all(out["s"] < 1)

    loss = ZINBLoss()(y, out["pi"], out["n"], out["p"], out["s"])
    assert torch.isfinite(loss)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"
    print("test_model_and_zinb PASSED")


def test_metrics_eq33_40():
    # Slot 0: 1 positive at idx 0, pred highest at idx 0 -> recall=1.0, prec=1.0
    # Slot 1: 1 positive at idx 1, pred highest at idx 0 -> recall=0.0, prec=(2-1)/2=0.5
    y_true = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    y_pred = np.array([[0.9, 0.2, 0.1], [0.8, 0.3, 0.1]])
    m = compute_metrics(y_true, y_pred)
    assert np.isclose(m["Recall"], 50.0), f"Expected 50.0, got {m['Recall']}"
    assert np.isclose(m["Precision"], 75.0), f"Expected 75.0, got {m['Precision']}"
    print("test_metrics_eq33_40 PASSED")


def test_leakage_free_scaler(tmp_path="/tmp/test_dualrisk_split.npz"):
    n_t, n_v, h_f = 100, 5, 10
    x = np.random.rand(n_t, n_v, h_f).astype(np.float32)
    # Inject extreme outlier ONLY in test split (last 20%)
    x[85:, :, 0] = 1000.0
    y = np.zeros((n_t, n_v), dtype=np.float32)
    n_c = np.zeros((n_t, n_v), dtype=np.int32)
    adj_norm = np.eye(n_v, dtype=np.float32)
    tod = np.arange(n_t) % 24
    dow = (np.arange(n_t) // 24) % 7
    np.savez(tmp_path, X=x, Y=y, N=n_c, adj_norm=adj_norm, tod=tod, dow=dow)

    ds_tr, ds_va, ds_te, _, meta = load_dataset_splits(tmp_path, seq_len=12)
    assert meta["x_max"][0] <= 1.0, "Scaler leaked test outlier into train normalization!"
    assert ds_tr.x_norm[:70].max() <= 1.0 + 1e-6
    assert ds_te.x_norm[85:, :, 0].max() > 100.0
    print("test_leakage_free_scaler PASSED")


if __name__ == "__main__":
    test_model_and_zinb()
    test_metrics_eq33_40()
    test_leakage_free_scaler()

