"""
network/sweep_huber.py
======================
Sweep HUBER_DELTA for the Huber loss, then compare best Huber vs MSE baseline.

All runs use the current default supervised config:
  model=unet_attn, mask_ratio=0.3, lambda_smooth=0.001, epochs=500, patience=50

val_mse is always pure MSE (regardless of training loss) so the comparison is fair.

Usage (from repo root):
    conda run -n aims python network/sweep_huber.py \\
        --processed_dir processed --data_dir data
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HUBER_DELTAS = [0.02, 0.05, 0.1, 0.2, 0.5]
MODEL        = "unet_attn"


def _run(cmd):
    print(f"  $ python network/train.py {' '.join(str(c) for c in cmd[2:])}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  FAILED (exit {result.returncode})")
        for line in result.stderr.strip().splitlines()[-8:]:
            print(f"    {line}")
    return result.returncode == 0


def _best_val_mse(hist_path: Path) -> float:
    if not hist_path.exists():
        return float("inf")
    with open(hist_path) as f:
        history = json.load(f)
    vals = [h["val_mse"] for h in history if h.get("val_mse") is not None]
    return min(vals) if vals else float("inf")


def _stop_epoch(hist_path: Path) -> int:
    if not hist_path.exists():
        return 0
    with open(hist_path) as f:
        history = json.load(f)
    return max(h["epoch"] for h in history) if history else 0


def _n_generated(processed: Path) -> int:
    p = processed / "generated_xyz.npy"
    return len(np.load(p)) if p.exists() else 0


def main():
    parser = argparse.ArgumentParser(description="Huber delta sweep + MSE comparison")
    parser.add_argument("--processed_dir", default="processed")
    parser.add_argument("--data_dir",      default="data")
    parser.add_argument("--epochs",        type=int, default=500)
    parser.add_argument("--patience",      type=int, default=50)
    args = parser.parse_args()

    processed = Path(args.processed_dir)
    ckpt_dir  = processed / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{MODEL}_best.pt"
    hist_path = processed / f"loss_history_{MODEL}.json"

    py       = sys.executable
    base_cmd = [py, "network/train.py",
                "--processed_dir", str(processed),
                "--data_dir",      args.data_dir,
                "--out_dir",       str(processed),
                "--model",         MODEL,
                "--mask_ratio",    "0.3",
                "--lambda_smooth", "0.001",
                "--epochs",        str(args.epochs),
                "--patience",      str(args.patience),
                "--save_every",    "9999"]

    hdr = "=" * 72

    # ── Phase 1: Huber delta sweep ────────────────────────────────────────────
    print(hdr)
    print(f"Phase 1: Huber delta sweep — {len(HUBER_DELTAS)} runs  (model={MODEL})")
    print(f"  Fixed: mask_ratio=0.3, lambda_smooth=0.001, epochs={args.epochs}, patience={args.patience}")
    print(hdr)

    huber_results = []
    for i, delta in enumerate(HUBER_DELTAS, 1):
        print(f"\n[{i}/{len(HUBER_DELTAS)}]  loss=huber  huber_delta={delta}")
        cmd = base_cmd + ["--loss", "huber", "--huber_delta", str(delta)]
        ok  = _run(cmd)

        vm     = _best_val_mse(hist_path)
        npt    = _n_generated(processed)
        nepoch = _stop_epoch(hist_path)
        if ok:
            print(f"  → val_mse={vm:.6f}  generated={npt:,} pts  stopped@epoch={nepoch}")
        else:
            vm, npt, nepoch = float("inf"), 0, 0

        saved = ckpt_dir / f"sweep_huber_d{delta}.pt"
        if ok and best_ckpt.exists():
            shutil.copy(best_ckpt, saved)

        huber_results.append({
            "delta": delta, "val_mse": vm, "n_pts": npt,
            "stopped_epoch": nepoch, "ok": ok,
        })

    huber_results_sorted = sorted(huber_results, key=lambda r: r["val_mse"])
    best_delta   = huber_results_sorted[0]["delta"]
    best_huber   = huber_results_sorted[0]["val_mse"]

    print(f"\n{hdr}")
    print("Phase 1 results  (sorted by val_mse ↑ better)")
    print(hdr)
    print(f"{'huber_delta':>12}  {'val_mse':>12}  {'gen_pts':>8}  {'epoch':>6}")
    print("-" * 46)
    for j, r in enumerate(huber_results_sorted):
        tag = " ← BEST" if j == 0 else ""
        print(f"{r['delta']:>12.3f}  {r['val_mse']:>12.6f}  "
              f"{r['n_pts']:>8,}  {r['stopped_epoch']:>6}{tag}")

    # ── Phase 2: MSE baseline ─────────────────────────────────────────────────
    print(f"\n{hdr}")
    print("Phase 2: MSE baseline run  (same config, --loss mse)")
    print(hdr)

    cmd_mse = base_cmd + ["--loss", "mse"]
    print(f"\n[1/1]  loss=mse")
    ok_mse   = _run(cmd_mse)
    mse_val  = _best_val_mse(hist_path)
    mse_npt  = _n_generated(processed)
    mse_ep   = _stop_epoch(hist_path)
    if ok_mse:
        print(f"  → val_mse={mse_val:.6f}  generated={mse_npt:,} pts  stopped@epoch={mse_ep}")
        saved_mse = ckpt_dir / "sweep_mse_baseline.pt"
        if best_ckpt.exists():
            shutil.copy(best_ckpt, saved_mse)
    else:
        mse_val, mse_npt, mse_ep = float("inf"), 0, 0

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{hdr}")
    print("COMPARISON  —  best Huber vs MSE  (val_mse, lower is better)")
    print(hdr)
    print(f"  best Huber (delta={best_delta})  : val_mse = {best_huber:.6f}")
    print(f"  MSE baseline              : val_mse = {mse_val:.6f}")

    if best_huber < mse_val:
        pct = 100 * (mse_val - best_huber) / mse_val
        winner = f"Huber (delta={best_delta})  wins by {pct:.1f}%"
    elif mse_val < best_huber:
        pct = 100 * (best_huber - mse_val) / best_huber
        winner = f"MSE  wins by {pct:.1f}%"
    else:
        winner = "Tie"
    print(f"\n  WINNER: {winner}")

    # ── Save results ──────────────────────────────────────────────────────────
    out = processed / "sweep_huber_results.json"
    with open(out, "w") as f:
        json.dump({
            "huber_runs":   huber_results,
            "mse_baseline": {"val_mse": mse_val, "n_pts": mse_npt, "stopped_epoch": mse_ep},
            "best_huber_delta": best_delta,
            "winner": winner,
        }, f, indent=2)

    print(f"\n{hdr}")
    print("SWEEP COMPLETE")
    print(hdr)
    print(f"Results saved to: {out}")


if __name__ == "__main__":
    main()
