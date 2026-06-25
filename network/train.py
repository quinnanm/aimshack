"""
train.py
========
Trains a depth image completion network on the merged sparse point cloud.
Self-supervised: trains on observed depth cells, predicts the full grid.

Both vision and radar clouds are converted to the radar sensor spherical
frame (az, el, depth) before being used as input — this ensures both
modalities share a physically meaningful coordinate space.

Usage:
    # Train from scratch
    python train.py --processed_dir ../processed --data_dir ..

    # Resume training from checkpoint
    python train.py --processed_dir ../processed --data_dir .. \\
                    --resume ../processed/checkpoints/unet_small_best.pt

    # Inference only (no training)
    python train.py --processed_dir ../processed --data_dir .. \\
                    --inference_only

    # Try a different architecture
    python train.py --processed_dir ../processed --data_dir .. \\
                    --model simple_cnn --epochs 300

Output:
    {out_dir}/generated_xyz.npy        — new points only (network predictions)
    {out_dir}/generated_full_xyz.npy   — original merged + new points
    {out_dir}/submission/sparse/0/     — COLMAP model ready for evaluation
    {out_dir}/checkpoints/{model}_best.pt
    {out_dir}/checkpoints/{model}_epoch{N}.pt
"""

import argparse
import numpy as np
import torch
import torch.optim as optim
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coords import spherical_to_cartesian, radar_to_colmap
from export import export_colmap_model
from config import (DEFAULT_MODEL, DEFAULT_EPOCHS, DEFAULT_LR, DEFAULT_LAMBDA_SMOOTH,
                    DEFAULT_PRINT_EVERY, DEFAULT_SAVE_EVERY, AZ_STEP, EL_STEP)
from network.dataset  import DepthImageDataset
from network.models   import get_model
from network.evaluate import evaluate_prediction


# =============================================================================
# Loss functions
# =============================================================================

def masked_mse(pred, target, mask):
    """MSE only on observed (masked) cells — the self-supervised signal."""
    diff  = (pred - target) ** 2
    denom = mask.sum().clamp(min=1.0)
    return (diff * mask).sum() / denom


def smoothness_loss(pred):
    """Total variation — encourages spatially smooth depth predictions."""
    dh = (pred[:, :, 1:, :] - pred[:, :, :-1, :]) ** 2
    dw = (pred[:, :, :, 1:] - pred[:, :, :, :-1]) ** 2
    return dh.mean() + dw.mean()


# =============================================================================
# Inference
# =============================================================================

def run_inference(model, dataset, inp_t, processed_dir, data_dir, out_dir, model_name):
    """
    Run inference on a trained model and save outputs.
    Called both after training and in --inference_only mode.
    """
    model.eval()
    with torch.no_grad():
        pred_norm = model(inp_t).squeeze().cpu().numpy()   # (H, W)

    # Decode: new cells only, in radar sensor spherical frame
    sph_new = dataset.decode_prediction(pred_norm)         # (M, 3) az,el,depth

    # Convert: sensor spherical -> sensor Cartesian -> COLMAP world frame
    xyz_sensor = spherical_to_cartesian(sph_new)
    xyz_new    = radar_to_colmap(xyz_sensor,
                                  dataset.cam_R,
                                  dataset.cam_t,
                                  dataset.scale)

    # Full output = original merged cloud + network-predicted new points
    merged_xyz = np.load(Path(processed_dir) / "merged_xyz.npy")
    xyz_full   = np.vstack([merged_xyz, xyz_new])

    print(f"\n── Inference results ───────────────────────────────────")
    print(f"  Original merged points : {len(merged_xyz):,}")
    print(f"  New points predicted   : {len(xyz_new):,}")
    print(f"  Total output points    : {len(xyz_full):,}")

    # Evaluate against baseline
    print()
    evaluate_prediction(xyz_full, merged_xyz,
                        label=f"{model_name} full output vs baseline")

    # Save
    out_dir = Path(out_dir)
    np.save(out_dir / "generated_xyz.npy",      xyz_new)
    np.save(out_dir / "generated_full_xyz.npy", xyz_full)
    print(f"\nSaved generated_xyz.npy      ({len(xyz_new):,} new pts)")
    print(f"Saved generated_full_xyz.npy ({len(xyz_full):,} total pts)")

    # Export COLMAP model for submission
    export_colmap_model(
        out_dir     = out_dir / "submission" / "sparse" / "0",
        cameras_src = str(Path(data_dir) / "cameras.bin"),
        images_src  = str(Path(data_dir) / "images.bin"),
        xyz         = xyz_full,
        rgb         = None,
    )

    return xyz_new, xyz_full


# =============================================================================
# Training
# =============================================================================

def train(args):
    device = ("cuda"  if torch.cuda.is_available() else
              "mps"   if torch.backends.mps.is_available() else
              "cpu")
    print(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    dataset = DepthImageDataset(
        processed_dir = args.processed_dir,
        data_dir      = args.data_dir,
        az_step       = args.az_step,
        el_step       = args.el_step,
        augment       = True,
    )
    # Clean input for inference — built directly from the raw arrays so no noise is applied.
    # The training loop draws a fresh augmented input each epoch via dataset[0].
    inp_clean = torch.from_numpy(
        np.stack([dataset.depth_norm, dataset.mask_image], axis=0).astype(np.float32)
    ).unsqueeze(0).to(device)
    _, target_t, mask_t = dataset[0]   # target is always clean (see dataset.py)
    target_t = target_t.unsqueeze(0).to(device)
    mask_t   = mask_t.unsqueeze(0).to(device)

    print(f"Input grid: {dataset.H} x {dataset.W}  "
          f"({int(mask_t.sum().item()):,} observed cells)")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = get_model(args.model).to(device)

    ckpt_dir  = Path(args.out_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{args.model}_best.pt"

    # Load checkpoint if provided
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.exists():
            model.load_state_dict(torch.load(resume_path, map_location=device))
            print(f"Loaded checkpoint: {resume_path}")
        else:
            print(f"Warning: checkpoint '{resume_path}' not found — "
                  f"{'aborting' if args.inference_only else 'training from scratch'}")
            if args.inference_only:
                return
    elif args.inference_only:
        if best_ckpt.exists():
            model.load_state_dict(torch.load(best_ckpt, map_location=device))
            print(f"Loaded best checkpoint: {best_ckpt}")
        else:
            print(f"No checkpoint at {best_ckpt} and no --resume given. "
                  f"Run training first.")
            return

    # ── Inference only ─────────────────────────────────────────────────────
    if args.inference_only:
        print("Inference only — skipping training")
        run_inference(model, dataset, inp_clean,
                      args.processed_dir, args.data_dir,
                      args.out_dir, args.model)
        return

    # ── Training loop ──────────────────────────────────────────────────────
    opt   = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    print(f"\nTraining {args.model} for {args.epochs} epochs "
          f"(lr={args.lr}, lambda_smooth={args.lambda_smooth}) ...")

    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()

        inp_aug, _, _ = dataset[0]
        inp_aug = inp_aug.unsqueeze(0).to(device)

        opt.zero_grad()
        pred        = model(inp_aug)
        loss_mse    = masked_mse(pred, target_t, mask_t)
        loss_smooth = smoothness_loss(pred)
        loss        = loss_mse + args.lambda_smooth * loss_smooth

        loss.backward()
        opt.step()
        sched.step()

        if epoch % args.print_every == 0 or epoch == 1:
            print(f"  epoch {epoch:>5d}/{args.epochs}  "
                  f"loss={loss.item():.6f}  "
                  f"(mse={loss_mse.item():.6f}  "
                  f"smooth={loss_smooth.item():.6f})  "
                  f"lr={sched.get_last_lr()[0]:.2e}")

        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save(model.state_dict(), best_ckpt)

        if epoch % args.save_every == 0:
            torch.save(model.state_dict(),
                       ckpt_dir / f"{args.model}_epoch{epoch:04d}.pt")

    print(f"\nBest loss: {best_loss:.6f}")
    print(f"Best checkpoint: {best_ckpt}")

    # Reload best weights before inference
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    run_inference(model, dataset, inp_clean,
                  args.processed_dir, args.data_dir,
                  args.out_dir, args.model)


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train depth completion network on sparse point cloud"
    )
    parser.add_argument("--processed_dir", default="../processed",
                        help="Output directory from preprocess.py")
    parser.add_argument("--data_dir",      default="..",
                        help="Raw data directory (cameras.bin, images.bin)")
    parser.add_argument("--out_dir",       default="../processed",
                        help="Where to save generated clouds and checkpoints")
    parser.add_argument("--model",         default=DEFAULT_MODEL,
                        choices=["simple_cnn", "unet_small", "unet_deep"],
                        help=f"Network architecture (default: {DEFAULT_MODEL})")
    parser.add_argument("--resume",        default=None,
                        help="Checkpoint .pt to load (for resume or inference)")
    parser.add_argument("--inference_only", action="store_true",
                        help="Skip training, run inference on saved checkpoint")
    parser.add_argument("--epochs",        type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument("--lr",            type=float, default=DEFAULT_LR)
    parser.add_argument("--az_step",       type=float, default=AZ_STEP)
    parser.add_argument("--el_step",       type=float, default=EL_STEP)
    parser.add_argument("--lambda_smooth", type=float, default=DEFAULT_LAMBDA_SMOOTH)
    parser.add_argument("--print_every",   type=int,   default=DEFAULT_PRINT_EVERY)
    parser.add_argument("--save_every",    type=int,   default=DEFAULT_SAVE_EVERY)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()