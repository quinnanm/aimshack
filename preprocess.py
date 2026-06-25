"""
preprocess.py
=============
Loads the baseline precomputed files, aligns the radar cloud to the COLMAP
frame, merges with the sparse vision cloud, and saves everything as numpy
arrays for fast downstream use.

Required input files (set DATA_DIR or pass --data_dir):
    Sparse_COLMAP_All_images.zip
    images.bin
    cameras.bin
    00750.bin

Outputs written to OUT_DIR (default: ./processed/):
    vision_xyz.npy      (N, 3) float64 — sparse vision points in COLMAP frame
    vision_rgb.npy      (N, 3) uint8   — vision point colors
    radar_xyz.npy       (M, 3) float64 — aligned radar points in COLMAP frame
    radar_raw.npy       (M, 7) float32 — raw radar (x,y,z,RCS,vr,vr_comp,t_id)
    merged_xyz.npy      (N+M, 3) float64
    merged_rgb.npy      (N+M, 3) uint8
    scale.npy           scalar float64 — metric->COLMAP scale
    colmap_output/sparse/0/
        cameras.bin
        images.bin
        points3D.bin    — merged cloud in COLMAP binary format (for evaluation)
"""

import os
import re
import struct
import zipfile
import tempfile
import argparse
import numpy as np
from pathlib import Path

from export import export_colmap_model
from coords import radar_to_colmap, compute_scale_from_poses
from config import RADAR_FRAME


# =============================================================================
# Config
# =============================================================================
DEFAULT_DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_DIR  = os.path.join(DEFAULT_DATA_DIR, "processed")


# =============================================================================
# I/O helpers
# =============================================================================

def load_vision_from_zip(zip_path: str):
    """
    Load sparse vision cloud from Sparse_COLMAP_All_images.zip.
    Returns (xyz: float64 (N,3), rgb: uint8 (N,3)).
    The temporary directory is cleaned up once data is loaded into memory.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)

        model_dir = None
        for candidate in tmp.rglob("points3D.bin"):
            md = candidate.parent
            if (md / "cameras.bin").exists() and (md / "images.bin").exists():
                model_dir = md
                break
        if model_dir is None:
            raise RuntimeError(f"No valid COLMAP model found inside {zip_path}")

        xyz, rgb = _read_points3D_bin(str(model_dir / "points3D.bin"))
    return xyz, rgb


def _read_points3D_bin(path: str):
    """Read COLMAP points3D.bin -> (xyz float64, rgb uint8)."""
    xyz_list, rgb_list = [], []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(8)
            x, y, z = struct.unpack("<ddd", f.read(24))
            r, g, b = struct.unpack("<BBB", f.read(3))
            f.read(8)
            track_len = struct.unpack("<Q", f.read(8))[0]
            f.read(8 * track_len)
            xyz_list.append([x, y, z])
            rgb_list.append([r, g, b])
    return (np.array(xyz_list, dtype=np.float64),
            np.array(rgb_list, dtype=np.uint8))


def read_images_bin(path: str) -> dict:
    """Read COLMAP images.bin -> dict[frame_stem -> {R, t, C}]."""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4)
            q  = struct.unpack("<4d", f.read(32))
            tv = struct.unpack("<3d", f.read(24))
            f.read(4)
            nm = b""
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                nm += ch
            npts = struct.unpack("<Q", f.read(8))[0]
            f.read(npts * 24)
            R = _qvec2R(q)
            t = np.array(tv)
            out[nm.decode()] = dict(R=R, t=t, C=-R.T @ t)
    return out


def _qvec2R(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def _frame_stem(name: str) -> str:
    m = re.search(r"(\d+)", os.path.basename(name))
    return m.group(1) if m else os.path.splitext(os.path.basename(name))[0]


# =============================================================================
# Main
# =============================================================================

def main(data_dir: str, out_dir: str):
    data_dir = Path(data_dir)
    out_dir  = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Vision cloud ───────────────────────────────────────────────────────
    print("Loading sparse vision cloud...")
    vision_xyz, vision_rgb = load_vision_from_zip(
        str(data_dir / "Sparse_COLMAP_All_images.zip")
    )
    print(f"  {len(vision_xyz):,} points")

    # ── 2. Radar alignment (via coords.py) ────────────────────────────────────
    print("Aligning radar to COLMAP frame...")
    imgs        = read_images_bin(str(data_dir / "images.bin"))
    imgs_by_num = {_frame_stem(k): v for k, v in imgs.items()}

    scale = compute_scale_from_poses(imgs_by_num)
    print(f"  metric->COLMAP scale: {scale:.4f}")

    if RADAR_FRAME not in imgs_by_num:
        raise KeyError(f"Frame {RADAR_FRAME} not registered in COLMAP model")

    im       = imgs_by_num[RADAR_FRAME]
    radar_raw = np.fromfile(str(data_dir / f"{RADAR_FRAME}.bin"), dtype=np.float32).reshape(-1, 7)
    radar_xyz = radar_to_colmap(
        radar_xyz = radar_raw[:, :3].astype(np.float64),
        cam_R     = im["R"],
        cam_t     = im["t"],
        scale     = scale,
    )
    print(f"  {len(radar_xyz):,} radar points")

    radar_rgb = np.full((len(radar_xyz), 3), 255, dtype=np.uint8)

    # ── 3. Merge ──────────────────────────────────────────────────────────────
    merged_xyz = np.vstack([vision_xyz, radar_xyz])
    merged_rgb = np.vstack([vision_rgb, radar_rgb])
    print(f"Merged: {len(merged_xyz):,} points "
          f"({len(vision_xyz):,} vision + {len(radar_xyz):,} radar)")

    # ── 4. Save numpy arrays ──────────────────────────────────────────────────
    print(f"Saving numpy arrays to {out_dir} ...")
    np.save(out_dir / "vision_xyz.npy", vision_xyz)
    np.save(out_dir / "vision_rgb.npy", vision_rgb)
    np.save(out_dir / "radar_xyz.npy",  radar_xyz)
    np.save(out_dir / "radar_raw.npy",  radar_raw)
    np.save(out_dir / "merged_xyz.npy", merged_xyz)
    np.save(out_dir / "merged_rgb.npy", merged_rgb)
    np.save(out_dir / "scale.npy",      np.array(scale))
    print("  vision_xyz/rgb, radar_xyz/raw, merged_xyz/rgb, scale")

    # ── 5. Export baseline COLMAP model via export.py ─────────────────────────
    print("Exporting baseline COLMAP model...")
    export_colmap_model(
        out_dir     = out_dir / "colmap_output" / "sparse" / "0",
        cameras_src = str(data_dir / "cameras.bin"),
        images_src  = str(data_dir / "images.bin"),
        xyz         = merged_xyz,
        rgb         = merged_rgb,
    )

    print("\nDone. Processed files:")
    for f in sorted(out_dir.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(out_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess baseline AIMS hackathon data"
    )
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR,
                        help="Directory containing raw input files")
    parser.add_argument("--out_dir",  default=DEFAULT_OUT_DIR,
                        help="Directory to write processed outputs")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir)