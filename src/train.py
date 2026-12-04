"""Training and multi-seed evaluation pipeline for DualRisk (Phase 1 baseline)."""

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch

from src.data.dataset import load_dataset_splits
from src.losses.zinb import ZINBLoss
from src.models.dualrisk import DualRisk
from src.utils.metrics import compute_metrics
from src.utils.seed import get_device, set_seed

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _gnorm(params) -> float:
    sq = 0.0
    for pr in params:
        if pr.grad is not None:
            sq += float(pr.grad.detach().pow(2).sum().item())
    return sq ** 0.5


def evaluate_arrays(
    model: DualRisk,
    x_norm: torch.Tensor,
    y_all: torch.Tensor,
    tod_all: torch.Tensor,
    dow_all: torch.Tensor,
    n_counts_all: np.ndarray,
    indices: np.ndarray,
    seq_len: int,
    batch_size: int,
    criterion: ZINBLoss,
    device: torch.device,
) -> Dict:
    model.eval()
    total_loss = 0.0
    n_samples = len(indices)
    y_trues, y_preds, c_hats, s_hats, pi_hats, n_hats, p_hats = [], [], [], [], [], [], []
    offsets = torch.arange(-seq_len, 0, device=device)

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            idx_np = indices[start : start + batch_size]
            idx_t = torch.from_numpy(idx_np).to(device)
            x_win = x_norm[idx_t[:, None] + offsets[None, :]]
            tod = tod_all[idx_t]
            dow = dow_all[idx_t]
            y_t = y_all[idx_t]

            out = model(x_win, tod, dow)
            loss = criterion(y_t, out["pi"], out["n"], out["p"], out["s"])
            bsz = len(idx_np)
            total_loss += float(loss.item()) * bsz

            y_trues.append(y_t.cpu().numpy())
            y_preds.append(out["y_hat"].cpu().numpy())
            c_hats.append(out["c_hat"].cpu().numpy())
            s_hats.append(out["s"].cpu().numpy())
            pi_hats.append(out["pi"].cpu().numpy())
            n_hats.append(out["n"].cpu().numpy())
            p_hats.append(out["p"].cpu().numpy())

    y_true_arr = np.concatenate(y_trues, axis=0)
    y_pred_arr = np.concatenate(y_preds, axis=0)
    metrics = compute_metrics(y_true_arr, y_pred_arr)
    metrics["loss"] = total_loss / max(n_samples, 1)

    outputs = {
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
        "c_hat": np.concatenate(c_hats, axis=0),
        "s": np.concatenate(s_hats, axis=0),
        "pi": np.concatenate(pi_hats, axis=0),
        "n": np.concatenate(n_hats, axis=0),
        "p": np.concatenate(p_hats, axis=0),
        "n_counts": n_counts_all[indices],
    }
    return {"metrics": metrics, "outputs": outputs}


def train_single_run(
    dataset_name: str,
    npz_path: str,
    hidden_dim: int,
    seed: int,
    seq_len: int = 12,
    num_blocks: int = 4,
    num_heads: int = 8,
    lr: float = 1e-4,
    batch_size: int = 32,
    epochs: int = 100,
    patience: int = 15,
    save_dir: str = REPO_ROOT,
    prefer_mps: bool = True,
) -> Dict:
    set_seed(seed)
    device = get_device(prefer_mps=prefer_mps)

    ds_train, ds_val, ds_test, adj_norm, meta = load_dataset_splits(
        npz_path, seq_len=seq_len
    )

    # Preload full tensors on compute device (dataset is ~25MB total)
    x_norm_dev = torch.from_numpy(ds_train.x_norm).to(device)
    y_dev = torch.from_numpy(ds_train.y).to(device)
    tod_dev = torch.from_numpy(ds_train.tod).to(device)
    dow_dev = torch.from_numpy(ds_train.dow).to(device)
    offsets = torch.arange(-seq_len, 0, device=device)

    train_idx = ds_train.indices
    val_idx = ds_val.indices
    test_idx = ds_test.indices

    model = DualRisk(
        num_nodes=meta["num_nodes"],
        in_features=meta["in_features"],
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        adj_norm=adj_norm,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = ZINBLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    enc_params = (
        list(model.input_proj.parameters())
        + list(model.blocks.parameters())
        + list(model.w_fuse.parameters())
        + [model.emb_region]
        + list(model.emb_time.parameters())
        + list(model.emb_day.parameters())
        + list(model.w_id.parameters())
    )
    prob_params = (
        list(model.mlp_pi.parameters())
        + list(model.mlp_n.parameters())
        + list(model.mlp_p.parameters())
    )
    sev_params = list(model.mlp_s.parameters())

    ckpt_dir = os.path.join(save_dir, "checkpoints", dataset_name)
    log_dir = os.path.join(save_dir, "logs", dataset_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"dualrisk_seed{seed}.pt")
    resume_path = os.path.join(ckpt_dir, f"resume_seed{seed}.pt")
    metrics_path = os.path.join(log_dir, f"metrics_seed{seed}.json")

    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            m = json.load(f)
        print(f"[{dataset_name} seed={seed}] Already completed, skipping (MAE={m['MAE']:.4f}, Recall={m['Recall']:.2f}%)")
        return m

    best_val_loss = float("inf")
    best_epoch = -1
    no_improve = 0
    start_epoch = 1
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_mae": [],
        "val_recall": [],
        "dead_n_ratio": [],
        "dead_p_ratio": [],
        "p_ge_1_ratio": [],
        "grad_norm_enc": [],
        "grad_norm_prob": [],
        "grad_norm_sev": [],
    }

    rng = np.random.default_rng(seed)
    elapsed_prev = 0.0
    if os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optim_state"])
        best_val_loss = ckpt["best_val_loss"]
        best_epoch = ckpt["best_epoch"]
        no_improve = ckpt["no_improve"]
        start_epoch = ckpt["epoch"] + 1
        history = ckpt["history"]
        rng.bit_generator.state = ckpt["rng_state"]
        elapsed_prev = ckpt.get("elapsed_s", 0.0)
        print(f"[{dataset_name} seed={seed}] Resuming from epoch {start_epoch} (best_ep={best_epoch}, best_val={best_val_loss:.4f})")

    t0 = time.time()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        perm = rng.permutation(train_idx)
        ep_loss_t = torch.zeros((), device=device)
        dead_n_t = torch.zeros((), dtype=torch.long, device=device)
        dead_p_t = torch.zeros((), dtype=torch.long, device=device)
        p_ge1_t = torch.zeros((), dtype=torch.long, device=device)
        elem_cnt = 0
        g_enc_list, g_prob_list, g_sev_list = [], [], []

        n_batches = (len(perm) + batch_size - 1) // batch_size
        for b_i in range(n_batches):
            idx_np = perm[b_i * batch_size : (b_i + 1) * batch_size]
            idx_t = torch.from_numpy(idx_np).to(device)
            x_win = x_norm_dev[idx_t[:, None] + offsets[None, :]]
            tod = tod_dev[idx_t]
            dow = dow_dev[idx_t]
            y_t = y_dev[idx_t]

            optimizer.zero_grad()
            out = model(x_win, tod, dow)
            loss = criterion(y_t, out["pi"], out["n"], out["p"], out["s"])
            loss.backward()

            if b_i % 40 == 0 or b_i == n_batches - 1:
                g_enc_list.append(_gnorm(enc_params))
                g_prob_list.append(_gnorm(prob_params))
                g_sev_list.append(_gnorm(sev_params))

            optimizer.step()

            bsz = len(idx_np)
            ep_loss_t += loss.detach() * bsz
            with torch.no_grad():
                dead_n_t += (out["n_raw"] <= 0.0).sum()
                dead_p_t += (out["p_raw"] <= 0.0).sum()
                p_ge1_t += (out["p_raw"] >= 1.0).sum()
                elem_cnt += out["n_raw"].numel()

        train_loss = float(ep_loss_t.item()) / max(len(perm), 1)
        val_res = evaluate_arrays(
            model, x_norm_dev, y_dev, tod_dev, dow_dev, ds_val.n_counts,
            val_idx, seq_len, batch_size, criterion, device
        )
        val_loss = val_res["metrics"]["loss"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mae"].append(val_res["metrics"]["MAE"])
        history["val_recall"].append(val_res["metrics"]["Recall"])
        history["dead_n_ratio"].append(float(dead_n_t.item()) / max(elem_cnt, 1))
        history["dead_p_ratio"].append(float(dead_p_t.item()) / max(elem_cnt, 1))
        history["p_ge_1_ratio"].append(float(p_ge1_t.item()) / max(elem_cnt, 1))
        history["grad_norm_enc"].append(float(np.mean(g_enc_list)))
        history["grad_norm_prob"].append(float(np.mean(g_prob_list)))
        history["grad_norm_sev"].append(float(np.mean(g_sev_list)))

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1

        # Save resumable epoch state
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "no_improve": no_improve,
                "history": history,
                "rng_state": rng.bit_generator.state,
                "elapsed_s": elapsed_prev + (time.time() - t0),
            },
            resume_path,
        )

        if epoch == 1 or epoch % 10 == 0 or no_improve == patience:
            print(
                f"[{dataset_name} seed={seed}] ep={epoch:03d} "
                f"tr_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_MAE={val_res['metrics']['MAE']:.4f} val_Rec={val_res['metrics']['Recall']:.2f}% "
                f"dead_n={history['dead_n_ratio'][-1]:.2f} dead_p={history['dead_p_ratio'][-1]:.2f}"
            )

        if no_improve >= patience:
            print(f"[{dataset_name} seed={seed}] Early stopping at epoch {epoch} (best={best_epoch})")
            break

    train_time = elapsed_prev + (time.time() - t0)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    t_inf0 = time.time()
    test_res = evaluate_arrays(
        model, x_norm_dev, y_dev, tod_dev, dow_dev, ds_test.n_counts,
        test_idx, seq_len, batch_size, criterion, device
    )
    inf_time = time.time() - t_inf0

    test_metrics = test_res["metrics"]
    test_metrics["best_epoch"] = best_epoch
    test_metrics["train_time_s"] = train_time
    test_metrics["inference_time_s"] = inf_time
    test_metrics["num_params"] = n_params

    # Save history, metrics, and test predictions for diagnostics/visualizations
    with open(os.path.join(log_dir, f"history_seed{seed}.json"), "w") as f:
        json.dump(history, f, indent=2)
    with open(metrics_path, "w") as f:
        json.dump(test_metrics, f, indent=2)
    np.savez_compressed(
        os.path.join(log_dir, f"test_preds_seed{seed}.npz"),
        **test_res["outputs"],
    )
    if os.path.exists(resume_path):
        os.remove(resume_path)

    print(
        f"[{dataset_name} seed={seed}] TEST: "
        f"MAE={test_metrics['MAE']:.4f}, MSE={test_metrics['MSE']:.4f}, "
        f"R2={test_metrics['R2']:.4f}, EVS={test_metrics['EVS']:.4f}, "
        f"Recall={test_metrics['Recall']:.2f}%, Precision={test_metrics['Precision']:.2f}% "
        f"(inf={inf_time:.2f}s)"
    )
    return test_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["brooklyn", "chicago"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if args.dataset == "brooklyn":
        npz_path = os.path.join(REPO_ROOT, "data", "processed", "brooklyn_2021.npz")
        hidden_dim = 64
    else:
        npz_path = os.path.join(REPO_ROOT, "data", "processed", "chicago_2022.npz")
        hidden_dim = 128

    all_metrics = []
    for s in args.seeds:
        m = train_single_run(
            dataset_name=args.dataset,
            npz_path=npz_path,
            hidden_dim=hidden_dim,
            seed=s,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            lr=args.lr,
            prefer_mps=not args.cpu,
        )
        all_metrics.append(m)

    # Aggregate all completed seeds present in log_dir
    import glob
    log_dir = os.path.join(REPO_ROOT, "logs", args.dataset)
    metric_files = sorted(glob.glob(os.path.join(log_dir, "metrics_seed*.json")))
    loaded_metrics = []
    loaded_seeds = []
    for mf in metric_files:
        with open(mf) as f:
            loaded_metrics.append(json.load(f))
        loaded_seeds.append(int(os.path.basename(mf).replace("metrics_seed", "").replace(".json", "")))

    summary = {}
    for k in ["MAE", "MSE", "R2", "EVS", "Recall", "Precision"]:
        vals = [m[k] for m in loaded_metrics]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    summary["num_params"] = loaded_metrics[0]["num_params"]
    summary["mean_inference_time_s"] = float(np.mean([m["inference_time_s"] for m in loaded_metrics]))
    summary["seeds"] = loaded_seeds

    out_sum = os.path.join(log_dir, "phase1_summary.json")
    with open(out_sum, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== {args.dataset.upper()} MULTI-SEED SUMMARY ===")
    for k in ["MAE", "MSE", "R2", "EVS", "Recall", "Precision"]:
        print(f"  {k:10s}: {summary[k]['mean']:.4f} +/- {summary[k]['std']:.4f}")


if __name__ == "__main__":
    main()

