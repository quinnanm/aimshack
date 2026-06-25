"""
export.py
=========
Writes point clouds in COLMAP sparse model format for evaluation/submission.

Usage (CLI):
    # Export merged baseline
    python export.py --xyz processed/merged_xyz.npy \
                     --rgb processed/merged_rgb.npy \
                     --cameras cameras.bin \
                     --images  images.bin \
                     --out_dir submission/sparse/0

    # Export network output (no rgb — will use white)
    python export.py --xyz generated_xyz.npy \
                     --cameras cameras.bin \
                     --images  images.bin \
                     --out_dir submission_generated/sparse/0

Usage (API):
    from export import export_colmap_model

    export_colmap_model(
        out_dir     = "submission/sparse/0",
        cameras_src = "cameras.bin",
        images_src  = "images.bin",
        xyz         = merged_xyz,   # np.ndarray (N, 3) float64
        rgb         = merged_rgb,   # np.ndarray (N, 3) uint8, or None for white
    )
"""

import struct
import shutil
import argparse
import numpy as np
from pathlib import Path


# =============================================================================
# Core writer
# =============================================================================

def write_points3D_bin(path, xyz: np.ndarray, rgb: np.ndarray):
    """
    Write (N,3) xyz float64 + (N,3) rgb uint8 as a COLMAP points3D.bin file.

    Parameters
    ----------
    path : str or Path
    xyz  : (N, 3) float64
    rgb  : (N, 3) uint8
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    rgb = np.asarray(rgb, dtype=np.uint8)
    if xyz.shape[0] != rgb.shape[0]:
        raise ValueError(f"xyz ({xyz.shape[0]}) and rgb ({rgb.shape[0]}) row counts differ")
    if xyz.shape[1] != 3 or rgb.shape[1] != 3:
        raise ValueError("xyz and rgb must be (N, 3)")

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(xyz)))
        for i, (pt, c) in enumerate(zip(xyz, rgb), start=1):
            f.write(struct.pack("<Q", i))
            f.write(struct.pack("<ddd", *pt))
            f.write(struct.pack("<BBB", int(c[0]), int(c[1]), int(c[2])))
            f.write(struct.pack("<d", 0.0))   # reprojection error
            f.write(struct.pack("<Q", 0))     # track length = 0


def export_colmap_model(out_dir, cameras_src: str, images_src: str,
                        xyz: np.ndarray, rgb: np.ndarray = None):
    """
    Write a complete COLMAP sparse model directory:
        out_dir/cameras.bin
        out_dir/images.bin
        out_dir/points3D.bin

    Parameters
    ----------
    out_dir     : str or Path — directory to write into (created if absent)
    cameras_src : str — path to source cameras.bin
    images_src  : str — path to source images.bin
    xyz         : (N, 3) float64 — point positions in COLMAP frame
    rgb         : (N, 3) uint8, optional — point colors (white if None)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if rgb is None:
        rgb = np.full((len(xyz), 3), 255, dtype=np.uint8)

    shutil.copy(cameras_src, out_dir / "cameras.bin")
    shutil.copy(images_src,  out_dir / "images.bin")
    write_points3D_bin(out_dir / "points3D.bin", xyz, rgb)

    size_mb = (out_dir / "points3D.bin").stat().st_size / 1e6
    print(f"Exported {len(xyz):,} points -> {out_dir}  "
          f"(points3D.bin: {size_mb:.1f} MB)")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Export a point cloud as a COLMAP sparse model"
    )
    parser.add_argument("--xyz",      required=True,
                        help=".npy file of shape (N, 3) float64 — point positions")
    parser.add_argument("--rgb",      default=None,
                        help=".npy file of shape (N, 3) uint8 — colors (white if omitted)")
    parser.add_argument("--cameras",  required=True,
                        help="Source cameras.bin")
    parser.add_argument("--images",   required=True,
                        help="Source images.bin")
    parser.add_argument("--out_dir",  required=True,
                        help="Output directory (e.g. submission/sparse/0)")
    args = parser.parse_args()

    xyz = np.load(args.xyz)
    rgb = np.load(args.rgb) if args.rgb else None

    export_colmap_model(
        out_dir     = args.out_dir,
        cameras_src = args.cameras,
        images_src  = args.images,
        xyz         = xyz,
        rgb         = rgb,
    )


if __name__ == "__main__":
    main()