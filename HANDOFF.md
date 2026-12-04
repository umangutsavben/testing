# DualRisk Replication, Diagnostic Audit & Optimization — GPU Migration Handoff

This repository contains the modular PyTorch replication of **"DualRisk: A Two-Branch Model for Sparse Traffic Accident Risk Forecasting"** (Wang et al., *IEEE TITS*, Vol. 25, No. 12, Dec 2024) and the pre-built real-world benchmark datasets, checkpoints, and logs ready to continue on a CUDA GPU machine.

---

## 1. Repository Layout & Portability
All hardcoded paths have been removed; scripts resolve `REPO_ROOT` dynamically relative to file location.

- `src/models/dualrisk.py` — Exact `DualRisk` implementation (Eqs. 2–32: Input Embedding + Positional Encoding, 4 DSTE Encoder Blocks with 8-head Temporal Attention, Static Road GCN, 8-head Dynamic Spatial Attention, Gated Fusion, FFN, Temporal Readout, STID Identity Attaching, Two-Branch MLPs).
- `src/losses/zinb.py` — `ZINBLoss` (Eq. 30) with minimal documented numerical safety clamps (`pi, p in [1e-6, 1-1e-6]`, `n >= 1e-6`, `s in [1e-4, 1-1e-4]`).
- `src/utils/metrics.py` — `compute_metrics` implementing exact Eqs. (33)–(40) (`MAE`, `MSE`, `R2`, `EVS`, top-$N^{+,i}$ `Recall`, and `Precision`).
- `src/utils/seed.py` — `set_seed`, `get_device` (automatically prioritizes `cuda`, then `mps`, then `cpu`).
- `src/data/dataset.py` — Chronological 70% Train / 10% Val / 20% Test split with leakage-free Min-Max scaling fit strictly on `[0 : train_end]`.
- `src/train.py` — Multi-seed training loop with epoch-level resumable checkpointing (`checkpoints/{dataset}/resume_seed{s}.pt`) and automatic skipping of completed seeds (`logs/{dataset}/metrics_seed{s}.json`).
- `src/evaluate.py` — Prints Table II verification table, plots training/val NLL curves, and generates Fig. 6 branch asynchronicity plot.
- `tests/test_dualrisk.py` — Unit tests for model/loss gradients, metrics Eqs. (33)–(40), and leakage-free scaling.

---

## 2. Preprocessed Datasets (Tracked in `data/processed/`)
Both datasets are already downloaded from real open-data portals, spatially joined, and cached as compressed `.npz` tensors (`data/raw/` is excluded via `.gitignore`):

1. **`data/processed/brooklyn_2021.npz`** (3.4 MB)
   - `N_t = 8,760` (1/1/2021 – 12/31/2021, 1-hour slots), `N_v = 67` Taxi Zones (61 Brooklyn + 6 touching Queens border zones), `H_f = 10`
   - `36,598` accidents (`5.87%` non-zero slots; Table I: `36,354`)
   - `31,493` road segments, `358` road adjacency edges
2. **`data/processed/chicago_2022.npz`** (5.7 MB)
   - `N_t = 8,760` (1/1/2022 – 12/31/2022, 1-hour slots), `N_v = 77` Community Areas, `H_f = 10`
   - `107,411` accidents (`13.56%` non-zero slots; Table I: `107,151`)
   - `56,242` road segments, `394` road adjacency edges

---

## 3. Exact Checkpoint State (Where We Paused)

### Brooklyn (`H_e = 64`, `323,528` params)
- **`seed=42` COMPLETED:**
  - `MAE=0.1461`, `MSE=0.1321`, `R2=0.0354`, `EVS=0.0356`, `Recall=16.57%`, `Precision=94.70%` (`best_epoch=65`, stopped ep `80`)
  - Saved: `checkpoints/brooklyn/dualrisk_seed42.pt`, `logs/brooklyn/metrics_seed42.json`, `history_seed42.json`, `test_preds_seed42.npz`
- **`seed=43` COMPLETED:**
  - `MAE=0.1480`, `MSE=0.1320`, `R2=0.0363`, `EVS=0.0364`, `Recall=16.50%`, `Precision=94.69%` (`best_epoch=57`, stopped ep `72`)
  - Saved: `checkpoints/brooklyn/dualrisk_seed43.pt`, `logs/brooklyn/metrics_seed43.json`, `history_seed43.json`, `test_preds_seed43.npz`
- **`seed=44` PAUSED AT EPOCH 33 (resumable!):**
  - `checkpoints/brooklyn/resume_seed44.pt` saved at `epoch=33`, `best_epoch=31`, `best_val_loss=0.2773`, `no_improve=2` (loads with `map_location="cpu"` and resumes seamlessly onto CUDA).

### Chicago (`H_e = 128`, `1,270,920` params vs. paper `1.235M`)
- **Not yet trained** (`data/processed/chicago_2022.npz` is ready).

---

## 4. Quick-Start Commands on GPU Machine
```bash
# 1. Verify environment & unit tests
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
PYTHONPATH=. python tests/test_dualrisk.py

# 2. Resume & complete Phase 1 Brooklyn (resumes seed 44 from ep 34; can run 5-10 seeds on CUDA!)
PYTHONPATH=. python -u -m src.train --dataset brooklyn --seeds 42 43 44 45 46
PYTHONPATH=. python -u -m src.evaluate --dataset brooklyn

# 3. Run Phase 1 Chicago (5-10 seeds on CUDA)
PYTHONPATH=. python -u -m src.train --dataset chicago --seeds 42 43 44 45 46
PYTHONPATH=. python -u -m src.evaluate --dataset chicago
```

