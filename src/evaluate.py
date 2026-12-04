"""Phase 1 reporting: Table II verification, loss curves, and Fig. 6 branch asynchronicity plot."""

import argparse
import glob
import json
import os
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PAPER_TABLE_II = {
    "brooklyn": {
        "MAE": 0.1524,
        "MSE": 0.1354,
        "R2": 0.1327,
        "EVS": 0.1357,
        "Recall": 17.37,
        "Precision": 86.49,
        "num_params": None,
    },
    "chicago": {
        "MAE": 0.6186,
        "MSE": 1.1693,
        "R2": 0.2288,
        "EVS": 0.2419,
        "Recall": 29.86,
        "Precision": 88.10,
        "num_params": 1235000,
    },
}


def plot_loss_curves(dataset: str, log_dir: str, fig_dir: str) -> str:
    hist_files = sorted(glob.glob(os.path.join(log_dir, "history_seed*.json")))
    if not hist_files:
        return ""
    plt.figure(figsize=(8, 4.5))
    for i, hf in enumerate(hist_files):
        with open(hf) as f:
            h = json.load(f)
        epochs = np.arange(1, len(h["train_loss"]) + 1)
        alpha = 0.35 if i > 0 else 0.85
        lbl_tr = "Train NLL (seed 0)" if i == 0 else None
        lbl_va = "Val NLL (seed 0)" if i == 0 else None
        plt.plot(epochs, h["train_loss"], color="tab:blue", alpha=alpha, label=lbl_tr)
        plt.plot(epochs, h["val_loss"], color="tab:orange", linestyle="--", alpha=alpha, label=lbl_va)

    plt.title(f"DualRisk Phase 1 Training & Validation NLL ({dataset.capitalize()})")
    plt.xlabel("Epoch")
    plt.ylabel("ZINB NLL")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(fig_dir, f"{dataset}_phase1_loss_curves.png")
    plt.savefig(out_path, dpi=180)
    plt.close()
    return out_path


def plot_branch_asynchronicity(
    npz_path: str, preds_path: str, fig_dir: str, dataset: str = "chicago"
) -> str:
    """
    Replicate Fig. 6: visualize predicted Probability Branch (c_hat) vs Severity Branch (s)
    on the highest-accident region over a 1-week window (May 13-20, 2022 for Chicago),
    each min-max normalized to [0, 1].
    """
    data = np.load(npz_path)
    preds = np.load(preds_path)
    y_all = data["Y"]  # (8760, N_v)
    n_t = y_all.shape[0]
    val_end = int(n_t * 0.8)  # test start index

    # Region with highest total accidents in test set (or full year)
    region_idx = int(np.argmax(y_all.sum(axis=0)))
    c_hat = preds["c_hat"][:, region_idx]
    s_hat = preds["s"][:, region_idx]

    # Pick 1-week (168h) window starting at peak-risk day in test split
    test_daily_risk = []
    n_days = len(c_hat) // 24
    for d in range(n_days):
        test_daily_risk.append(preds["y_true"][d * 24 : (d + 1) * 24].sum())
    peak_day = int(np.argmax(test_daily_risk)) if n_days > 7 else 0
    start_h = min(peak_day * 24, max(0, len(c_hat) - 168))
    end_h = min(start_h + 168, len(c_hat))

    c_win = c_hat[start_h:end_h]
    s_win = s_hat[start_h:end_h]

    def minmax(a):
        rng = a.max() - a.min()
        return (a - a.min()) / rng if rng > 1e-8 else np.zeros_like(a)

    c_norm = minmax(c_win)
    s_norm = minmax(s_win)

    start_date = pd.Timestamp("2022-01-01" if dataset == "chicago" else "2021-01-01") + pd.Timedelta(hours=val_end + start_h)
    times = pd.date_range(start_date, periods=len(c_norm), freq="h")

    plt.figure(figsize=(10, 4))
    plt.plot(times, c_norm, label="Probability Branch (c_hat)", color="tab:blue", linewidth=1.6)
    plt.plot(times, s_norm, label="Severity Branch (s)", color="tab:orange", linestyle="--", linewidth=1.6)
    plt.title(f"DualRisk Branch Asynchronicity ({dataset.capitalize()}, Region idx={region_idx}, 1-Week Window)")
    plt.xlabel("Datetime")
    plt.ylabel("Normalized Prediction Value")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(fig_dir, f"{dataset}_phase1_fig6_asynchronicity.png")
    plt.savefig(out_path, dpi=180)
    plt.close()
    return out_path


def load_or_build_summary(log_dir: str) -> Dict:
    summary_path = os.path.join(log_dir, "phase1_summary.json")
    metric_files = sorted(glob.glob(os.path.join(log_dir, "metrics_seed*.json")))
    if not metric_files:
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                return json.load(f)
        raise FileNotFoundError(f"No metrics found in {log_dir}")
    all_m, seeds = [], []
    for mf in metric_files:
        with open(mf) as f:
            all_m.append(json.load(f))
        seed_str = os.path.basename(mf).replace("metrics_seed", "").replace(".json", "")
        seeds.append(int(seed_str))
    summary = {}
    for k in ["MAE", "MSE", "R2", "EVS", "Recall", "Precision"]:
        vals = [m[k] for m in all_m]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    summary["num_params"] = all_m[0]["num_params"]
    summary["mean_inference_time_s"] = float(np.mean([m["inference_time_s"] for m in all_m]))
    summary["seeds"] = seeds
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def print_verification_table(dataset: str, log_dir: str) -> None:
    s = load_or_build_summary(log_dir)
    ref = PAPER_TABLE_II[dataset]
    print(f"\n=== PHASE 1 VERIFICATION TABLE: {dataset.upper()} ===")
    print(f"Seeds: {s['seeds']} | Params: {s['num_params']:,} | Inf time: {s['mean_inference_time_s']:.2f}s")
    print(f"{'Metric':<12} | {'Replicated (mean +/- std)':<28} | {'Paper Table II':<14}")
    print("-" * 60)
    for k in ["MAE", "MSE", "R2", "EVS", "Recall", "Precision"]:
        rep = f"{s[k]['mean']:.4f} +/- {s[k]['std']:.4f}"
        if k in ("Recall", "Precision"):
            rep = f"{s[k]['mean']:.2f}% +/- {s[k]['std']:.2f}%"
            ref_str = f"{ref[k]:.2f}%"
        else:
            ref_str = f"{ref[k]:.4f}"
        print(f"{k:<12} | {rep:<28} | {ref_str:<14}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["brooklyn", "chicago"], required=True)
    args = parser.parse_args()

    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    log_dir = os.path.join(base, "logs", args.dataset)
    fig_dir = os.path.join(base, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    print_verification_table(args.dataset, log_dir)
    p1 = plot_loss_curves(args.dataset, log_dir, fig_dir)
    print(f"Saved loss curve -> {p1}")

    pred_files = sorted(glob.glob(os.path.join(log_dir, "test_preds_seed*.npz")))
    if pred_files:
        npz_path = os.path.join(
            base,
            "data/processed",
            "brooklyn_2021.npz" if args.dataset == "brooklyn" else "chicago_2022.npz",
        )
        p2 = plot_branch_asynchronicity(npz_path, pred_files[0], fig_dir, args.dataset)
        print(f"Saved asynchronicity plot -> {p2}")


if __name__ == "__main__":
    main()

