"""End-to-end Phase 1 runner for a given dataset (preprocess -> multi-seed train -> evaluate)."""

import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["brooklyn", "chicago"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root

    npz_path = (
        os.path.join(repo_root, "data", "processed", "brooklyn_2021.npz")
        if args.dataset == "brooklyn"
        else os.path.join(repo_root, "data", "processed", "chicago_2022.npz")
    )
    if not os.path.exists(npz_path):
        mod = (
            "src.data.preprocess_brooklyn"
            if args.dataset == "brooklyn"
            else "src.data.preprocess_chicago"
        )
        print(f"=== Preprocessing {args.dataset} ===")
        subprocess.run([sys.executable, "-u", "-m", mod], env=env, check=True)

    print(f"=== Training DualRisk Phase 1 ({args.dataset}, seeds={args.seeds}) ===")
    cmd_train = [
        sys.executable,
        "-u",
        "-m",
        "src.train",
        "--dataset",
        args.dataset,
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--seeds",
        *[str(s) for s in args.seeds],
    ]
    subprocess.run(cmd_train, env=env, check=True)

    print(f"=== Evaluating & Plotting Phase 1 ({args.dataset}) ===")
    subprocess.run(
        [sys.executable, "-u", "-m", "src.evaluate", "--dataset", args.dataset],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()

