"""
densify_vision.py
=================
Dense vision point cloud generation using Depth Anything v2.

Requires: pip install transformers pillow

For each of the 33 camera images:
    1. Run Depth Anything v2 to get a dense per-pixel depth map (~80K–300K depth values)
    2. Fit an affine scale/shift to align the predicted depth with the known SfM anchor
       points visible in that image (converts from approximate model metres to COLMAP units)
    3. Back-project every valid pixel to a 3D point in COLMAP world frame
    4. Per-image voxel downsample for memory efficiency

Then across all images:
    5. Merge and voxel-downsample to remove cross-view duplicates
    6. Apply the same 3D outlier filter used by the radar model (vs merged_xyz)
    7. Optionally combine with radar network new points for a dual-model submission

Usage:
    # Dense vision only
    python network/densify_vision.py \\
        --processed_dir processed \\
        --data_dir data \\
        --images_dir data/images

    # Dual-model: vision dense + radar network new points
    python network/densify_vision.py \\
        --processed_dir processed \\
        --data_dir data \\
        --images_dir data/images \\
        --radar_xyz processed/generated_xyz.npy

Outputs (saved to --out_dir, default: processed/):
    vision_dense_xyz.npy              — new dense vision points (not in merged_xyz)
    dual_model_xyz.npy                — merged_xyz + radar_new + vision_dense
    dual_submission/sparse/0/         — COLMAP model ready for submission
"""

import argparse
import struct
import sys
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from export import export_colmap_model
from config import (
    DEPTH_MODEL_ID, DEPTH_VOXEL_SIZE, DEPTH_MAX_RANGE,
    DEPTH_BORDER_PX, DEPTH_MIN_ANCHORS, OUTLIER_3D_MAX_DIST,
)


# =============================================================================
# COLMAP binary readers
# =============================================================================

# Number of float64 params for each COLMAP camera model ID
_MODEL_NPARAMS = {
    0: 3,   # SIMPLE_PINHOLE   f, cx, cy
    1: 4,   # PINHOLE          fx, fy, cx, cy
    2: 4,   # SIMPLE_RADIAL    f, cx, cy, k1
    3: 5,   # RADIAL           f, cx, cy, k1, k2
    4: 8,   # OPENCV           fx, fy, cx, cy, k1, k2, p1, p2
    5: 8,   # OPENCV_FISHEYE   fx, fy, cx, cy, k1-k4
    6: 12,  # FULL_OPENCV
    7: 5,   # FOV              fx, fy, cx, cy, omega
    8: 4,   # SIMPLE_RADIAL_FISHEYE
    9: 5,   # RADIAL_FISHEYE
    10: 12, # THIN_PRISM_FISHEYE
}


def _read_cameras_bin(path: str) -> dict:
    """Read cameras.bin → {camera_id: {width, height, fx, fy, cx, cy}}."""
    cameras = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cam_id   = struct.unpack("<I", f.read(4))[0]
            model_id = struct.unpack("<i", f.read(4))[0]
            width    = struct.unpack("<Q", f.read(8))[0]
            height   = struct.unpack("<Q", f.read(8))[0]
            nparams  = _MODEL_NPARAMS.get(model_id, 4)
            params   = struct.unpack(f"<{nparams}d", f.read(8 * nparams))
            # Models with a single focal length use params[0] for both fx and fy
            if model_id in (0, 2, 3, 8, 9):
                fx = fy = params[0]; cx = params[1]; cy = params[2]
            else:
                fx = params[0]; fy = params[1]; cx = params[2]; cy = params[3]
            cameras[cam_id] = dict(width=int(width), height=int(height),
                                   fx=fx, fy=fy, cx=cx, cy=cy)
    return cameras


def _qvec2R(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def _read_images_bin(path: str) -> dict:
    """
    Read images.bin → {image_name: {R, t, C, camera_id}}.
    R : (3,3) world-to-camera rotation
    t : (3,)  world-to-camera translation  (x_cam = R @ x_world + t)
    C : (3,)  camera centre in world frame  (C = -R.T @ t)
    """
    images = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4)                                     # image_id (unused)
            q      = struct.unpack("<4d", f.read(32))
            tv     = struct.unpack("<3d", f.read(24))
            cam_id = struct.unpack("<I", f.read(4))[0]
            name   = b""
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                name += ch
            npts = struct.unpack("<Q", f.read(8))[0]
            f.read(npts * 24)                             # 2D keypoints (unused)
            R = _qvec2R(q)
            t = np.array(tv)
            images[name.decode()] = dict(R=R, t=t, C=-R.T @ t, camera_id=cam_id)
    return images


# =============================================================================
# Geometry helpers
# =============================================================================

def _project_sfm_anchors(xyz_world: np.ndarray,
                          R, t, fx, fy, cx, cy, W, H):
    """
    Project SfM 3D points (COLMAP world frame) into a camera image.
    Returns (u_px, v_px, d_colmap) for visible points only.
    d_colmap is the Z-depth in camera frame, already in COLMAP units.
    """
    # World → camera frame (row-vector form: x_cam = x_world @ R.T + t)
    X_cam = xyz_world @ R.T + t          # (N, 3)
    front = X_cam[:, 2] > 0.1            # must be in front of camera
    X_cam = X_cam[front]
    u = fx * X_cam[:, 0] / X_cam[:, 2] + cx
    v = fy * X_cam[:, 1] / X_cam[:, 2] + cy
    in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return (u[in_img].astype(int),
            v[in_img].astype(int),
            X_cam[in_img, 2])


def _fit_scale(d_pred: np.ndarray, d_colmap: np.ndarray):
    """
    Fit affine alignment: d_colmap ≈ s * d_pred + t_bias via least squares.
    Uses one round of outlier rejection (residuals > 2σ removed) before refitting.
    Returns (s, t_bias).
    """
    A = np.column_stack([d_pred, np.ones(len(d_pred))])
    params, _, _, _ = np.linalg.lstsq(A, d_colmap, rcond=None)
    residuals = np.abs(A @ params - d_colmap)
    keep = residuals < 2.0 * residuals.std() + 1e-8
    if keep.sum() >= 3:
        params, _, _, _ = np.linalg.lstsq(A[keep], d_colmap[keep], rcond=None)
    return float(params[0]), float(params[1])


def _back_project(depth_colmap: np.ndarray,
                  R, t, C, fx, fy, cx, cy,
                  max_depth_colmap: float, border: int) -> np.ndarray:
    """
    Back-project a (H, W) depth map (COLMAP units) to 3D world coordinates.

    Validity mask: depth > 0.1, depth < max_depth_colmap, not in border strip.
    Returns (M, 3) float64 in COLMAP world frame.

    Coordinate note:
        R is world-to-camera (x_cam_row = x_world_row @ R.T + t)
        Camera-to-world in row form: x_world_row = x_cam_row @ R + C
    """
    H, W = depth_colmap.shape
    row_idx = np.arange(H)
    col_idx = np.arange(W)
    mask = (
        (depth_colmap > 0.1) &
        (depth_colmap < max_depth_colmap) &
        (row_idx[:, None] >= border) & (row_idx[:, None] < H - border) &
        (col_idx[None, :] >= border) & (col_idx[None, :] < W - border)
    )
    v_idx, u_idx = np.where(mask)
    d = depth_colmap[v_idx, u_idx]

    # Pixel → camera frame (pinhole, no distortion correction)
    X_cam = np.column_stack([
        (u_idx - cx) / fx * d,
        (v_idx - cy) / fy * d,
        d,
    ])
    # Camera frame → COLMAP world frame (row-vector form: @ R, not @ R.T)
    return (X_cam @ R + C).astype(np.float64)


def _voxel_downsample(xyz: np.ndarray, voxel_size: float) -> np.ndarray:
    """
    Keep one point per voxel cell (the first point found in each cell).
    Uses a structured-dtype trick so np.unique operates on 3D keys directly.
    """
    if len(xyz) == 0:
        return xyz
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    dt = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
    struct_keys = np.empty(len(keys), dtype=dt)
    struct_keys["x"] = keys[:, 0]
    struct_keys["y"] = keys[:, 1]
    struct_keys["z"] = keys[:, 2]
    _, first_idx = np.unique(struct_keys, return_index=True)
    return xyz[first_idx]


# =============================================================================
# Depth model
# =============================================================================

def _load_depth_model(model_id: str, device: str):
    """
    Load Depth Anything v2 via HuggingFace transformers.
    Downloads ~97 MB on first call (Small model); cached for subsequent runs.
    """
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError:
        raise ImportError(
            "The 'transformers' package is required for vision densification.\n"
            "Install it with:  pip install transformers pillow"
        )
    import torch
    print(f"  Loading '{model_id}' ...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
    print(f"  Model loaded on {device}")
    return processor, model


def _predict_depth(image_pil, processor, model, device, target_hw: tuple) -> np.ndarray:
    """
    Run the depth model on a PIL image, upsample to target (H, W), return (H, W) numpy array.
    For Depth-Anything-V2-Metric-* the values are in approximate metres.
    """
    import torch
    import torch.nn.functional as F

    inputs = processor(images=image_pil, return_tensors="pt").to(device)
    with torch.no_grad():
        depth_raw = model(**inputs).predicted_depth   # (1, H', W')
    # Upsample to the original image resolution
    depth = F.interpolate(
        depth_raw.unsqueeze(1).float(),
        size=target_hw,        # (H, W)
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy()  # (H, W), approximate metres
    return depth.astype(np.float32)


# =============================================================================
# Main pipeline
# =============================================================================

def densify(args):
    import torch
    device = ("cuda" if torch.cuda.is_available() else
              "mps"  if torch.backends.mps.is_available() else
              "cpu")
    print(f"Device: {device}")

    processed_dir = Path(args.processed_dir)
    data_dir      = Path(args.data_dir)
    images_dir    = Path(args.images_dir)
    out_dir       = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load precomputed reference arrays ─────────────────────────────────────
    vision_xyz = np.load(processed_dir / "vision_xyz.npy")   # SfM cloud for anchoring
    merged_xyz = np.load(processed_dir / "merged_xyz.npy")   # full reference (vision + radar)
    scale      = float(np.load(processed_dir / "scale.npy"))
    print(f"Reference cloud : {len(merged_xyz):,} pts  (scale={scale:.4f})")

    # ── Load camera intrinsics and poses ─────────────────────────────────────
    cameras = _read_cameras_bin(str(data_dir / "cameras.bin"))
    images  = _read_images_bin(str(data_dir / "images.bin"))
    print(f"Cameras: {len(cameras)}   Images in reconstruction: {len(images)}")

    # ── Load depth model ─────────────────────────────────────────────────────
    processor, depth_model = _load_depth_model(args.model_id, device)

    max_depth_colmap = args.max_depth * scale   # clip threshold in COLMAP units

    # ── Per-image processing ─────────────────────────────────────────────────
    per_image_clouds = []
    n_found = n_skipped = 0

    for img_name in sorted(images):
        img_meta = images[img_name]

        # Locate the JPEG on disk (match by filename stem, try common extensions)
        stem     = Path(img_name).stem
        img_path = None
        for ext in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"):
            c = images_dir / f"{stem}{ext}"
            if c.exists():
                img_path = c
                break
        if img_path is None:
            n_skipped += 1
            continue

        cam = cameras[img_meta["camera_id"]]
        R, t, C = img_meta["R"], img_meta["t"], img_meta["C"]
        fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
        W, H = cam["width"], cam["height"]

        # 1. Run depth model
        from PIL import Image as PILImage
        image_pil  = PILImage.open(img_path).convert("RGB")
        depth_pred = _predict_depth(image_pil, processor, depth_model, device, (H, W))
        # Clip before scale fitting so sky/far-background don't skew the fit
        depth_pred = np.clip(depth_pred, 0.0, args.max_depth).astype(np.float64)

        # 2. Scale alignment: fit d_colmap = s * d_pred + t_bias
        u_anc, v_anc, d_colmap_anc = _project_sfm_anchors(
            vision_xyz, R, t, fx, fy, cx, cy, W, H
        )
        d_pred_anc = depth_pred[v_anc, u_anc]
        valid_anc  = d_pred_anc > 0.1
        n_valid    = int(valid_anc.sum())

        if n_valid < args.min_anchors:
            print(f"  SKIP {img_name}: only {n_valid} valid anchors (need {args.min_anchors})")
            n_skipped += 1
            continue

        s, t_bias = _fit_scale(d_pred_anc[valid_anc], d_colmap_anc[valid_anc])

        if s <= 0 or s > 20:
            print(f"  SKIP {img_name}: implausible scale s={s:.3f}")
            n_skipped += 1
            continue

        depth_colmap = s * depth_pred + t_bias

        # 3. Back-project valid pixels to COLMAP world frame
        xyz_img = _back_project(depth_colmap, R, t, C,
                                 fx, fy, cx, cy, max_depth_colmap, args.border_px)

        if len(xyz_img) == 0:
            n_skipped += 1
            continue

        # 4. Per-image voxel downsample (keeps memory bounded before merging)
        xyz_down = _voxel_downsample(xyz_img, args.voxel_size)
        per_image_clouds.append(xyz_down)
        n_found += 1
        print(f"  {img_name}: {n_valid:>4} anchors  s={s:.3f}  t_bias={t_bias:+.2f}  "
              f"{len(xyz_img):>7,} pts → {len(xyz_down):>6,} voxel-down")

    if n_skipped:
        print(f"\nSkipped {n_skipped} image(s) (not found / too few anchors / bad scale)")

    if not per_image_clouds:
        print("\nNo images processed. Check --images_dir points to the JPEG files.")
        return

    # ── Merge and global deduplication ───────────────────────────────────────
    xyz_all = np.vstack(per_image_clouds)
    print(f"\nMerged {n_found} images: {len(xyz_all):,} pts")

    xyz_all = _voxel_downsample(xyz_all, args.voxel_size)
    print(f"After global voxel downsample ({args.voxel_size:.3f} units): {len(xyz_all):,} pts")

    # ── Outlier filter: drop points far from any existing surface ─────────────
    if args.outlier_max_dist > 0 and len(xyz_all) > 0:
        nn_dists, _ = cKDTree(merged_xyz).query(xyz_all, k=1)
        keep      = nn_dists <= args.outlier_max_dist
        n_dropped = int((~keep).sum())
        xyz_all   = xyz_all[keep]
        if n_dropped:
            print(f"Outlier filter    : dropped {n_dropped:,} pts "
                  f"(>{args.outlier_max_dist:.1f} units from reference)")

    print(f"Vision dense pts  : {len(xyz_all):,}")

    # ── Save vision-dense cloud ───────────────────────────────────────────────
    np.save(out_dir / "vision_dense_xyz.npy", xyz_all)
    print(f"Saved → {out_dir / 'vision_dense_xyz.npy'}")

    # ── Build final combined cloud ────────────────────────────────────────────
    clouds = [merged_xyz, xyz_all]
    labels = [f"baseline ({len(merged_xyz):,})", f"vision dense ({len(xyz_all):,})"]

    if args.radar_xyz:
        radar_new = np.load(args.radar_xyz)
        clouds.insert(1, radar_new)
        labels.insert(1, f"radar new ({len(radar_new):,})")

    final_xyz = np.vstack(clouds)
    np.save(out_dir / "dual_model_xyz.npy", final_xyz)

    print(f"\n── Dual-model cloud ────────────────────────────────────")
    for lbl in labels:
        print(f"  {lbl}")
    print(f"  total: {len(final_xyz):,} pts")
    print(f"Saved → {out_dir / 'dual_model_xyz.npy'}")

    export_colmap_model(
        out_dir     = out_dir / "dual_submission" / "sparse" / "0",
        cameras_src = str(data_dir / "cameras.bin"),
        images_src  = str(data_dir / "images.bin"),
        xyz         = final_xyz,
        rgb         = None,
    )


# =============================================================================
# CLI
# =============================================================================

_REPO = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(
        description="Dense vision point cloud generation via Depth Anything v2"
    )
    parser.add_argument("--processed_dir", default=str(_REPO / "processed"),
                        help="Processed numpy directory (vision_xyz.npy, merged_xyz.npy, scale.npy)")
    parser.add_argument("--data_dir",      default=str(_REPO / "data"),
                        help="Raw data directory (cameras.bin, images.bin)")
    parser.add_argument("--images_dir",    required=True,
                        help="Directory containing the camera JPEG images "
                             "(00740.jpg – 00772.jpg)")
    parser.add_argument("--out_dir",       default=str(_REPO / "processed"),
                        help="Output directory (default: processed/)")
    parser.add_argument("--radar_xyz",     default=None,
                        help="Path to radar model new points to include in dual-model cloud "
                             "(e.g. processed/generated_xyz.npy). If omitted, builds "
                             "vision-only + baseline cloud.")
    parser.add_argument("--model_id",      default=DEPTH_MODEL_ID,
                        help=f"HuggingFace depth model ID (default: {DEPTH_MODEL_ID})")
    parser.add_argument("--voxel_size",    type=float, default=DEPTH_VOXEL_SIZE,
                        help=f"Voxel cell size for deduplication in COLMAP units "
                             f"(default: {DEPTH_VOXEL_SIZE})")
    parser.add_argument("--max_depth",     type=float, default=DEPTH_MAX_RANGE,
                        help=f"Clip depth predictions beyond this many metres "
                             f"(default: {DEPTH_MAX_RANGE})")
    parser.add_argument("--border_px",     type=int,   default=DEPTH_BORDER_PX,
                        help=f"Ignore depth within this many pixels of image edges "
                             f"(default: {DEPTH_BORDER_PX})")
    parser.add_argument("--min_anchors",   type=int,   default=DEPTH_MIN_ANCHORS,
                        help=f"Min SfM anchor points needed per image for scale fitting "
                             f"(default: {DEPTH_MIN_ANCHORS})")
    parser.add_argument("--outlier_max_dist", type=float, default=OUTLIER_3D_MAX_DIST,
                        help=f"Drop new points farther than this (COLMAP units) from "
                             f"merged_xyz. 0 = disabled. (default: {OUTLIER_3D_MAX_DIST})")
    args = parser.parse_args()
    densify(args)


if __name__ == "__main__":
    main()
