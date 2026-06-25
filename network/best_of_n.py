"""
network/best_of_n.py
====================
Train N times with default config, keep the best checkpoint (lowest val_mse),
run inference, then build the dual-model submission.

Usage (from repo root):
    conda run -n aims python network/best_of_n.py \\
        --processed_dir processed --data_dir data --n 3
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


def _run(cmd):
    print(f"  $ python network/train.py {' '.join(str(c) for c in cmd[2:])}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  FAILED (exit {result.returncode})")
        for line in result.stderr.strip().splitlines()[-10:]:
            print(f"    {line}")
    else:
        # Print last few lines of stdout so we can see progress
        for line in result.stdout.strip().splitlines()[-20:]:
            print(f"  {line}")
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
    parser = argparse.ArgumentParser(description="Best-of-N training runs")
    parser.add_argument("--processed_dir", default="processed")
    parser.add_argument("--data_dir",      default="data")
    parser.add_argument("--images_dir",    default="data/All_images",
                        help="Path to camera JPEGs for Depth Anything (dual model)")
    parser.add_argument("--num_runs",      type=int, default=3,
                        help="Number of training runs")
    parser.add_argument("--epochs",        type=int, default=500)
    parser.add_argument("--patience",      type=int, default=50)
    parser.add_argument("--no_dual",       action="store_true",
                        help="Skip the Depth Anything dual-model step")
    args = parser.parse_args()

    processed = Path(args.processed_dir)
    ckpt_dir  = processed / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "unet_attn_best.pt"
    hist_path = processed / "loss_history_unet_attn.json"

    py       = sys.executable
    train_cmd = [py, "network/train.py",
                 "--processed_dir", str(processed),
                 "--data_dir",      args.data_dir,
                 "--out_dir",       str(processed),
                 "--model",         "unet_attn",
                 "--epochs",        str(args.epochs),
                 "--patience",      str(args.patience),
                 "--save_every",    "9999"]

    hdr = "=" * 72

    # ── N training runs ───────────────────────────────────────────────────────
    print(hdr)
    print(f"Best-of-{args.num_runs}: training with default config (huber δ=0.02, mask_ratio=0.3)")
    print(hdr)

    results = []
    for i in range(1, args.num_runs + 1):
        print(f"\n── Run {i}/{args.num_runs} ──────────────────────────────────────────────────────")
        ok = _run(train_cmd)

        vm     = _best_val_mse(hist_path)
        nepoch = _stop_epoch(hist_path)
        npt    = _n_generated(processed)
        saved  = ckpt_dir / f"best_of_n_run{i}.pt"

        if ok and best_ckpt.exists():
            shutil.copy(best_ckpt, saved)
            shutil.copy(hist_path, processed / f"loss_history_unet_attn_run{i}.json")
            print(f"\n  Run {i}: val_mse={vm:.6f}  gen_pts={npt:,}  stopped@epoch={nepoch}")
        else:
            vm, npt, nepoch = float("inf"), 0, 0
            print(f"\n  Run {i}: FAILED")

        results.append({"run": i, "val_mse": vm, "n_pts": npt,
                        "stopped_epoch": nepoch, "ckpt": str(saved), "ok": ok})

    # ── Pick best ─────────────────────────────────────────────────────────────
    valid = [r for r in results if r["ok"]]
    if not valid:
        print("All runs failed — aborting.")
        return

    best = min(valid, key=lambda r: r["val_mse"])
    print(f"\n{hdr}")
    print("Results summary")
    print(hdr)
    print(f"{'run':>4}  {'val_mse':>12}  {'gen_pts':>8}  {'epoch':>6}")
    print("-" * 38)
    for r in results:
        tag = " ← BEST" if r["run"] == best["run"] else ""
        print(f"{r['run']:>4}  {r['val_mse']:>12.6f}  {r['n_pts']:>8,}  "
              f"{r['stopped_epoch']:>6}{tag}")

    print(f"\nBest run: {best['run']}  val_mse={best['val_mse']:.6f}")
    print(f"Checkpoint: {best['ckpt']}")

    # Restore best checkpoint and run inference to regenerate submission files
    best_src = Path(best["ckpt"])
    if best_src.exists():
        shutil.copy(best_src, best_ckpt)
        print(f"\nRestored best checkpoint → {best_ckpt}")

    print(f"\n{hdr}")
    print("Inference with best checkpoint → radar supervised submission")
    print(hdr)
    inf_cmd = [py, "network/train.py",
               "--processed_dir", str(processed),
               "--data_dir",      args.data_dir,
               "--out_dir",       str(processed),
               "--model",         "unet_attn",
               "--inference_only"]
    _run(inf_cmd)

    # ── Dual model ────────────────────────────────────────────────────────────
    if not args.no_dual:
        images_dir = Path(args.images_dir)
        if not images_dir.exists():
            print(f"\nSkipping dual model — {images_dir} not found. "
                  f"Run: unzip data/All_images.zip -d data/")
        else:
            print(f"\n{hdr}")
            print("Depth Anything vision densification → dual model submission")
            print(hdr)
            densify_cmd = [py, "network/densify_vision.py",
                           "--processed_dir", str(processed),
                           "--data_dir",      args.data_dir,
                           "--images_dir",    str(images_dir),
                           "--radar_xyz",     str(processed / "generated_xyz.npy")]
            _run(densify_cmd)

    print(f"\n{hdr}")
    print("DONE")
    print(hdr)
    print(f"  Radar supervised submission : processed/submission/sparse/0/")
    print(f"  Dual model submission       : processed/dual_submission/sparse/0/")
    print(f"  Best checkpoint             : {best_ckpt}")
    print(f"  Best val_mse                : {best['val_mse']:.6f}  (run {best['run']} of {args.num_runs})")


if __name__ == "__main__":
    main()
