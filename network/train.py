"""
train.py
========
Trains a depth image completion network on the sparse radar point cloud.
Three modes, controlled by --mask_ratio and --vision_mask_ratio:

  Self-supervised (default): network reconstructs all observed radar depth
    cells from a Gaussian-noise-corrupted copy of itself.
  Supervised (--mask_ratio 0.5): randomly hides 50% of radar cells; the
    network must predict them from the remaining 50%.
  Multimodal (--vision_mask_ratio): additionally projects the subset of
    vision points inside the radar's ~120° FOV onto the same az/el grid,
    giving the network 4 input channels instead of 2. Vision outside that
    FOV is still merged in COLMAP frame at the output stage.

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
import functools
import json
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from scipy.spatial import cKDTree

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coords import spherical_to_cartesian, radar_to_colmap
from export import export_colmap_model
from config import (DEFAULT_MODEL, DEFAULT_EPOCHS, DEFAULT_LR, DEFAULT_LAMBDA_SMOOTH,
                    DEFAULT_PRINT_EVERY, DEFAULT_SAVE_EVERY, AZ_STEP, EL_STEP,
                    DEFAULT_MASK_RATIO, DEFAULT_SUPERVISE_KEPT,
                    LAMBDA_RADAR, LAMBDA_VISION, OUTLIER_3D_MAX_DIST,
                    EARLY_STOP_PATIENCE, MAX_INTERP_DIST,
                    DEFAULT_LOSS, HUBER_DELTA)
from network.dataset  import DepthImageDataset
from network.models   import get_model
from network.evaluate import evaluate_prediction


# =============================================================================
# Loss functions
# =============================================================================

def masked_mse(pred, target, mask):
    """MSE only on masked cells."""
    diff  = (pred - target) ** 2
    denom = mask.sum().clamp(min=1.0)
    return (diff * mask).sum() / denom


def masked_huber(pred, target, mask, delta: float = 0.1):
    """Huber loss only on masked cells — robust to depth outliers.

    Behaves as MSE for |pred-target| < delta and as MAE (scaled) above it.
    delta is in normalised depth units; at depth_max≈80 m, delta=0.1 ≈ 8 m.
    Uses PyTorch's HuberLoss convention: 0.5*(x²/delta) below, |x|-0.5*delta above.
    Validation always uses masked_mse regardless, so runs remain comparable.
    """
    per_elem = F.huber_loss(pred, target, reduction="none", delta=delta)
    return (per_elem * mask).sum() / mask.sum().clamp(min=1.0)


def smoothness_loss(pred):
    """Total variation — encourages spatially smooth depth predictions."""
    dh = (pred[:, :, 1:, :] - pred[:, :, :-1, :]) ** 2
    dw = (pred[:, :, :, 1:] - pred[:, :, :, :-1]) ** 2
    return dh.mean() + dw.mean()


# =============================================================================
# Inference
# =============================================================================

def run_inference(model, dataset, inp_t, processed_dir, data_dir, out_dir, model_name,
                  outlier_max_dist: float = 0.0):
    """
    Run inference on a trained model and save outputs.
    Called both after training and in --inference_only mode.

    outlier_max_dist : drop predicted points farther than this (COLMAP units)
                       from the nearest point in merged_xyz. 0 = disabled.
    """
    model.eval()
    with torch.no_grad():
        pred_norm = model(inp_t).squeeze().cpu().numpy()   # (H, W)

    # Decode: new cells only, in radar sensor spherical frame
    # In multimodal mode decode_prediction also accepts cells near vision returns.
    sph_new = dataset.decode_prediction(pred_norm)         # (M, 3) az,el,depth

    # Convert: sensor spherical -> sensor Cartesian -> COLMAP world frame
    xyz_sensor = spherical_to_cartesian(sph_new)
    xyz_new    = radar_to_colmap(xyz_sensor,
                                  dataset.cam_R,
                                  dataset.cam_t,
                                  dataset.scale)

    # Full output = original merged cloud + network-predicted new points
    merged_xyz = np.load(Path(processed_dir) / "merged_xyz.npy")

    # 3D outlier filter: drop predicted points far from any existing surface.
    # These arise from cells where the network predicts a plausible-looking depth
    # in spherical space but that depth places the point far from the real scene.
    if outlier_max_dist > 0 and len(xyz_new) > 0:
        nn_dists, _ = cKDTree(merged_xyz).query(xyz_new, k=1)
        keep      = nn_dists <= outlier_max_dist
        n_dropped = int((~keep).sum())
        xyz_new   = xyz_new[keep]
        if n_dropped:
            print(f"  Outlier filter   : dropped {n_dropped:,} pts "
                  f"(>{outlier_max_dist:.1f} COLMAP units from reference)")

    xyz_full = np.vstack([merged_xyz, xyz_new])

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
    multimodal = args.vision_mask_ratio is not None

    dataset = DepthImageDataset(
        processed_dir     = args.processed_dir,
        data_dir          = args.data_dir,
        az_step           = args.az_step,
        el_step           = args.el_step,
        augment           = True,
        max_interp_dist   = args.max_interp_dist,
        mask_ratio        = args.mask_ratio,
        supervise_kept    = args.supervise_kept,
        vision_mask_ratio = args.vision_mask_ratio,
    )

    n_obs = int(dataset.mask_image.sum())
    print(f"Input grid: {dataset.H} x {dataset.W}  ({n_obs:,} radar cells observed)")
    if multimodal:
        n_v_obs = int(dataset.vision_mask_image.sum())
        print(f"            {' ' * len(f'{dataset.H} x {dataset.W}')}"
              f"  ({n_v_obs:,} vision cells in FOV)")

    # target_t: clean depth targets — constant across training, build once
    # Multimodal: (1, 2, H, W) stacking radar + vision targets
    # Radar-only : (1, 1, H, W)
    if multimodal:
        target_t = torch.from_numpy(
            np.stack([dataset.depth_norm, dataset.vision_depth_norm], axis=0
                     )[np.newaxis].astype(np.float32)
        ).to(device)
    else:
        target_t = torch.from_numpy(
            dataset.depth_norm[np.newaxis, np.newaxis].astype(np.float32)
        ).to(device)

    # inp_clean: full unmasked input (no held-out, no noise) — used at inference
    if multimodal:
        inp_clean = torch.from_numpy(
            np.stack([dataset.depth_norm, dataset.mask_image,
                      dataset.vision_depth_norm, dataset.vision_mask_image],
                     axis=0).astype(np.float32)
        ).unsqueeze(0).to(device)
    else:
        inp_clean = torch.from_numpy(
            np.stack([dataset.depth_norm, dataset.mask_image], axis=0).astype(np.float32)
        ).unsqueeze(0).to(device)

    # supervised = any held-out masking is in play (radar or vision)
    radar_supervised  = args.mask_ratio > 0
    vision_supervised = multimodal and args.vision_mask_ratio > 0
    supervised = radar_supervised or vision_supervised

    if not supervised:
        # Self-supervised: static loss mask covering all observed cells.
        # Multimodal + not supervised means vision_mask_ratio=0.0 (context only),
        # so the vision loss channel is zeros — no vision prediction loss.
        if multimodal:
            mask_t = torch.from_numpy(
                np.stack([dataset.mask_image,
                          np.zeros_like(dataset.vision_mask_image)],
                         axis=0)[np.newaxis].astype(np.float32)
            ).to(device)
        else:
            mask_t = torch.from_numpy(
                dataset.mask_image[np.newaxis, np.newaxis].astype(np.float32)
            ).to(device)
        val_inp_t = val_mask_t = None
    else:
        # Supervised: training mask re-randomised every epoch (acts as augmentation).
        # Build a fixed validation split once — clean, no augmentation — so
        # val_mse is a stable, comparable signal for checkpoint selection.
        mask_t = None
        dataset.augment = False
        val_inp_raw, _, val_mask_raw = dataset[0]
        dataset.augment = True
        val_inp_t  = val_inp_raw.unsqueeze(0).to(device)
        val_mask_t = val_mask_raw.unsqueeze(0).to(device)
        n_r_val = int(val_mask_t[:, 0].sum().item())
        print(f"  Supervised: {n_r_val:,} radar cells in fixed val split", end="")
        if multimodal and args.vision_mask_ratio > 0:
            n_v_val = int(val_mask_t[:, 1].sum().item())
            print(f" + {n_v_val:,} vision cells", end="")
        print(" (fresh random splits each training epoch)")

    # ── Model ─────────────────────────────────────────────────────────────────
    in_ch = 4 if multimodal else 2
    model = get_model(args.model, in_ch=in_ch).to(device)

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
                      args.out_dir, args.model,
                      outlier_max_dist=args.outlier_max_dist)
        return

    # ── Training loop ──────────────────────────────────────────────────────
    opt   = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    if args.mask_ratio > 0:
        mode_str = f"radar supervised (mask_ratio={args.mask_ratio}"
        if args.supervise_kept:
            mode_str += " +kept"
        mode_str += ")"
    else:
        mode_str = "radar self-supervised"
    if multimodal:
        if args.vision_mask_ratio > 0:
            mode_str += f" + vision supervised (vision_mask_ratio={args.vision_mask_ratio})"
        else:
            mode_str += " + vision context (no vision loss)"
    # Build training loss function (val_mse always uses masked_mse for comparability)
    if args.loss == "huber":
        loss_fn = functools.partial(masked_huber, delta=args.huber_delta)
        loss_label = f"huber(δ={args.huber_delta})"
    else:
        loss_fn    = masked_mse
        loss_label = "mse"

    print(f"\nTraining {args.model} (in_ch={in_ch}) for {args.epochs} epochs "
          f"(lr={args.lr}, loss={loss_label}, lambda_smooth={args.lambda_smooth}, {mode_str}) ...")

    best_loss         = float("inf")
    loss_history      = []
    epochs_no_improve = 0
    best_label = "val_mse" if supervised else "loss"

    for epoch in range(1, args.epochs + 1):
        model.train()

        if supervised:
            # Fetch input and loss mask from the SAME dataset call so they share
            # a consistent held-out split each epoch (random augmentation).
            inp_aug, _, mask_aug = dataset[0]
            train_mask = mask_aug.unsqueeze(0).to(device)
        else:
            inp_aug, _, _ = dataset[0]
            train_mask = mask_t

        inp_aug = inp_aug.unsqueeze(0).to(device)

        opt.zero_grad()
        pred = model(inp_aug)

        # Loss: single-channel pred supervised by each modality's held-out cells.
        # In multimodal mode pred (B,1,H,W) is compared against radar target
        # (ch 0) and vision target (ch 1) using their respective loss masks.
        if multimodal:
            loss_data = (
                args.lambda_radar  * loss_fn(pred, target_t[:, 0:1], train_mask[:, 0:1])
              + args.lambda_vision * loss_fn(pred, target_t[:, 1:2], train_mask[:, 1:2])
            )
        else:
            loss_data = loss_fn(pred, target_t, train_mask)

        loss_smooth = smoothness_loss(pred)
        loss        = loss_data + args.lambda_smooth * loss_smooth

        loss.backward()
        opt.step()
        sched.step()

        # ── Validation (supervised mode only) ──────────────────────────────
        # Evaluate on the fixed held-out split with a clean (noise-free) input.
        # This is a genuine measure of interpolation quality and is used to
        # select the best checkpoint.
        val_mse = None
        if val_inp_t is not None:
            model.eval()
            with torch.no_grad():
                pred_val = model(val_inp_t)
                if multimodal:
                    val_mse = (
                        args.lambda_radar  * masked_mse(pred_val, target_t[:, 0:1], val_mask_t[:, 0:1])
                      + args.lambda_vision * masked_mse(pred_val, target_t[:, 1:2], val_mask_t[:, 1:2])
                    ).item()
                else:
                    val_mse = masked_mse(pred_val, target_t, val_mask_t).item()
            model.train()

        if epoch % args.print_every == 0 or epoch == 1:
            val_str = f"  val_mse={val_mse:.6f}" if val_mse is not None else ""
            print(f"  epoch {epoch:>5d}/{args.epochs}  "
                  f"loss={loss.item():.6f}  "
                  f"(data={loss_data.item():.6f}  "
                  f"smooth={loss_smooth.item():.6f})"
                  f"{val_str}  lr={sched.get_last_lr()[0]:.2e}")

        # Record loss every epoch; flushed to disk after the loop.
        # "data" = training data loss (MSE or Huber); "val_mse" = always pure MSE
        # so val_mse is comparable across runs with different loss functions.
        loss_history.append({
            "epoch":   epoch,
            "loss":    loss.item(),
            "data":    loss_data.item(),
            "smooth":  loss_smooth.item(),
            "val_mse": val_mse,
            "lr":      sched.get_last_lr()[0],
        })

        # Use val_mse for checkpoint selection in supervised mode — it reflects
        # generalisation to unseen cells, not just reconstruction of seen ones.
        ckpt_metric = val_mse if val_mse is not None else loss.item()
        if ckpt_metric < best_loss:
            best_loss = ckpt_metric
            torch.save(model.state_dict(), best_ckpt)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch % args.save_every == 0:
            torch.save(model.state_dict(),
                       ckpt_dir / f"{args.model}_epoch{epoch:04d}.pt")

        if args.patience > 0 and epochs_no_improve >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} "
                  f"(no {best_label} improvement for {args.patience} epochs)")
            break

    print(f"\nBest {best_label}: {best_loss:.6f}")
    print(f"Best checkpoint: {best_ckpt}")

    # Save per-epoch loss history for plot_loss.py
    history_path = Path(args.out_dir) / f"loss_history_{args.model}.json"
    with open(history_path, "w") as f:
        json.dump(loss_history, f)
    print(f"Loss history  : {history_path}")

    # Reload best weights before inference
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    run_inference(model, dataset, inp_clean,
                  args.processed_dir, args.data_dir,
                  args.out_dir, args.model,
                  outlier_max_dist=args.outlier_max_dist)


# =============================================================================
# CLI
# =============================================================================

_REPO = Path(__file__).resolve().parent.parent   # network/train.py -> repo root


def main():
    parser = argparse.ArgumentParser(
        description="Train depth completion network on sparse point cloud"
    )
    parser.add_argument("--processed_dir", default=str(_REPO / "processed"),
                        help="Output directory from preprocess.py")
    parser.add_argument("--data_dir",      default=str(_REPO / "data"),
                        help="Raw data directory (cameras.bin, images.bin, *.bin radar)")
    parser.add_argument("--out_dir",       default=str(_REPO / "processed"),
                        help="Where to save generated clouds and checkpoints")
    parser.add_argument("--model",         default=DEFAULT_MODEL,
                        choices=["simple_cnn", "unet_small", "unet_attn", "unet_deep"],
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
    parser.add_argument("--loss",          default=DEFAULT_LOSS, choices=["mse", "huber"],
                        help=f"Training data loss function (default: {DEFAULT_LOSS}). "
                             f"'huber' is robust to depth outlier returns. "
                             f"Validation always uses MSE for comparability.")
    parser.add_argument("--huber_delta",   type=float, default=HUBER_DELTA,
                        help=f"Huber loss threshold in normalised depth units "
                             f"(default: {HUBER_DELTA} ≈ 8 m at depth_max≈80 m)")
    parser.add_argument("--print_every",    type=int,   default=DEFAULT_PRINT_EVERY)
    parser.add_argument("--save_every",     type=int,   default=DEFAULT_SAVE_EVERY)
    parser.add_argument("--mask_ratio",        type=float, default=DEFAULT_MASK_RATIO,
                        help="Fraction of observed radar cells held out as supervised targets "
                             "(0 = self-supervised; 0.5 = hold-out half; default: 0)")
    parser.add_argument("--supervise_kept",    action="store_true", default=DEFAULT_SUPERVISE_KEPT,
                        help="Also compute radar loss on kept (input) cells, not just held-out")
    parser.add_argument("--vision_mask_ratio", type=float, default=None,
                        help="Enable multimodal mode: project vision into radar FOV. "
                             "None = radar-only (default). "
                             "0.0 = use all in-FOV vision as context (no vision loss). "
                             ">0  = also hold out that fraction of vision cells as targets.")
    parser.add_argument("--lambda_radar",      type=float, default=LAMBDA_RADAR,
                        help=f"Loss weight for radar cells in multimodal mode (default: {LAMBDA_RADAR})")
    parser.add_argument("--lambda_vision",     type=float, default=LAMBDA_VISION,
                        help=f"Loss weight for vision cells in multimodal mode (default: {LAMBDA_VISION})")
    parser.add_argument("--max_interp_dist",   type=float, default=MAX_INTERP_DIST,
                        help=f"Max angular distance (degrees) from a real radar return "
                             f"within which network predictions are accepted at inference. "
                             f"(default: {MAX_INTERP_DIST})")
    parser.add_argument("--outlier_max_dist",  type=float, default=OUTLIER_3D_MAX_DIST,
                        help=f"Drop predicted points farther than this (COLMAP units ≈ metres) "
                             f"from the nearest reference point. 0 = disabled. "
                             f"(default: {OUTLIER_3D_MAX_DIST})")
    parser.add_argument("--patience",          type=int,   default=EARLY_STOP_PATIENCE,
                        help=f"Early stopping: halt after this many epochs without improvement "
                             f"in val_mse (supervised) or total loss (self-supervised). "
                             f"0 = disabled. (default: {EARLY_STOP_PATIENCE})")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()