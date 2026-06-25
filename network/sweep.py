"""
network/sweep.py
================
Hyperparameter sweep for the supervised radar model (unet_attn).

Phase 1 — Training sweep: mask_ratio × lambda_smooth.
  Metric: best val_mse (held-out cell prediction error).
  max_interp_dist is fixed at its default during training because it only
  affects inference, not the training loss or val_mse.

Phase 2 — Inference sweep: max_interp_dist.
  Uses the best Phase-1 checkpoint. Reports generated point count at each
  radius so you can see the quality/quantity tradeoff.

Results saved to processed/sweep_results.json.

Usage (from repo root):
    python network/sweep.py --processed_dir processed --data_dir data
    python network/sweep.py --processed_dir processed --data_dir data --epochs 300
"""

import argparse
import json
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np

# ── Sweep grid ────────────────────────────────────────────────────────────────
MASK_RATIOS      = [0.1, 0.2, 0.3, 0.5]
LAMBDA_SMOOTHS   = [0.001, 0.01, 0.1]
MAX_INTERP_DISTS = [2.0, 3.0, 5.0, 7.0]
MODEL            = "unet_attn"

# ── Helpers ───────────────────────────────────────────────────────────────────

def _run(cmd, label):
    print(f"  $ {' '.join(str(c) for c in cmd[2:])}")   # skip "python network/train.py"
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  FAILED (exit {result.returncode})")
        if result.stderr.strip():
            for line in result.stderr.strip().splitlines()[-6:]:
                print(f"    {line}")
    return result.returncode == 0


def _best_val_mse(history_path: Path) -> float:
    if not history_path.exists():
        return float("inf")
    with open(history_path) as f:
        history = json.load(f)
    vals = [h["val_mse"] for h in history if h.get("val_mse") is not None]
    return min(vals) if vals else float("inf")


def _stop_epoch(history_path: Path) -> int:
    if not history_path.exists():
        return 0
    with open(history_path) as f:
        history = json.load(f)
    return max(h["epoch"] for h in history) if history else 0


def _n_generated(processed_dir: Path) -> int:
    p = processed_dir / "generated_xyz.npy"
    return len(np.load(p)) if p.exists() else 0


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Hyperparameter sweep for supervised radar model"
    )
    parser.add_argument("--processed_dir", default="processed")
    parser.add_argument("--data_dir",      default="data")
    parser.add_argument("--epochs",        type=int, default=500,
                        help="Max training epochs per run (early stopping active)")
    parser.add_argument("--patience",      type=int, default=50)
    args = parser.parse_args()

    processed  = Path(args.processed_dir)
    ckpt_dir   = processed / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt  = ckpt_dir / f"{MODEL}_best.pt"
    hist_path  = processed / f"loss_history_{MODEL}.json"

    py = sys.executable
    base_cmd = [py, "network/train.py",
                "--processed_dir", str(processed),
                "--data_dir",      args.data_dir,
                "--out_dir",       str(processed),
                "--model",         MODEL,
                "--epochs",        str(args.epochs),
                "--patience",      str(args.patience),
                "--save_every",    "9999"]   # suppress periodic checkpoints during sweep

    # ── Phase 1: training sweep ───────────────────────────────────────────────
    grid   = list(product(MASK_RATIOS, LAMBDA_SMOOTHS))
    n_runs = len(grid)
    hdr    = "=" * 72

    print(hdr)
    print(f"Phase 1: training sweep — {n_runs} runs  "
          f"(mask_ratio × lambda_smooth, model={MODEL})")
    print(hdr)

    train_results = []

    for i, (mr, ls) in enumerate(grid, 1):
        tag = f"mr{mr}_ls{ls}"
        print(f"\n[{i}/{n_runs}]  mask_ratio={mr}  lambda_smooth={ls}")

        cmd = base_cmd + ["--mask_ratio",    str(mr),
                          "--lambda_smooth", str(ls)]
        ok = _run(cmd, tag)

        vm    = _best_val_mse(hist_path)
        npt   = _n_generated(processed)
        nepoch = _stop_epoch(hist_path)
        if ok:
            print(f"  → val_mse={vm:.6f}  generated={npt:,} pts  stopped@epoch={nepoch}")
        else:
            vm, npt, nepoch = float("inf"), 0, 0

        # Preserve checkpoint so the Phase-2 inference sweep can reuse it
        saved_ckpt = ckpt_dir / f"sweep_{tag}.pt"
        if ok and best_ckpt.exists():
            shutil.copy(best_ckpt, saved_ckpt)

        train_results.append({
            "mask_ratio": mr, "lambda_smooth": ls,
            "val_mse": vm, "n_pts": npt,
            "stopped_epoch": nepoch, "ok": ok,
        })

    train_results.sort(key=lambda r: r["val_mse"])

    print(f"\n{hdr}")
    print("Phase 1 results  (sorted by val_mse ↑ better)")
    print(hdr)
    print(f"{'mask_ratio':>12}  {'lambda_smooth':>13}  {'val_mse':>12}  "
          f"{'gen_pts':>8}  {'epoch':>6}")
    print("-" * 60)
    for j, r in enumerate(train_results):
        tag = " ← BEST" if j == 0 else ""
        print(f"{r['mask_ratio']:>12.2f}  {r['lambda_smooth']:>13.3f}  "
              f"{r['val_mse']:>12.6f}  {r['n_pts']:>8,}  "
              f"{r['stopped_epoch']:>6}{tag}")

    best_mr = train_results[0]["mask_ratio"]
    best_ls = train_results[0]["lambda_smooth"]
    best_saved = ckpt_dir / f"sweep_mr{best_mr}_ls{best_ls}.pt"
    print(f"\nBest training config: mask_ratio={best_mr}  lambda_smooth={best_ls}")

    # ── Phase 2: max_interp_dist inference sweep ──────────────────────────────
    print(f"\n{hdr}")
    print("Phase 2: max_interp_dist inference sweep (best training checkpoint)")
    print(f"Checkpoint: {best_saved}")
    print(hdr)

    interp_results = []
    for mid in MAX_INTERP_DISTS:
        print(f"\n  max_interp_dist={mid}")
        inf_cmd = [py, "network/train.py",
                   "--processed_dir",   str(processed),
                   "--data_dir",        args.data_dir,
                   "--out_dir",         str(processed),
                   "--model",           MODEL,
                   "--mask_ratio",      str(best_mr),
                   "--inference_only",
                   "--resume",          str(best_saved),
                   "--max_interp_dist", str(mid)]
        ok  = _run(inf_cmd, f"mid{mid}")
        npt = _n_generated(processed) if ok else 0
        print(f"  → generated={npt:,} pts")
        interp_results.append({"max_interp_dist": mid, "n_pts": npt, "ok": ok})

    print(f"\n{hdr}")
    print("Phase 2 results  (max_interp_dist vs generated points)")
    print(hdr)
    print(f"{'max_interp_dist':>16}  {'gen_pts':>10}")
    print("-" * 30)
    for r in interp_results:
        print(f"{r['max_interp_dist']:>16.1f}  {r['n_pts']:>10,}")

    # ── Save full results ─────────────────────────────────────────────────────
    out_path = processed / "sweep_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "training":    train_results,
            "interp":      interp_results,
            "best_config": {"mask_ratio": best_mr, "lambda_smooth": best_ls},
        }, f, indent=2)

    print(f"\n{hdr}")
    print("SWEEP COMPLETE")
    print(hdr)
    print(f"Results saved to: {out_path}")
    print(f"\nRecommended config:")
    print(f"  mask_ratio     = {best_mr}")
    print(f"  lambda_smooth  = {best_ls}")
    print(f"  max_interp_dist: pick from Phase 2 table above")
    print(f"  (checkpoint for best training run: {best_saved})")


if __name__ == "__main__":
    main()
