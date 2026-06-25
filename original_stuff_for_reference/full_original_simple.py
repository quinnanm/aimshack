"""
full_original_simple.py
=======================
Loads precomputed baseline files directly — no COLMAP rerun, no ICP.
Produces the merged image+radar point cloud (xyz, rgb arrays) and a 3D plot.

Required files in the same directory:
    Sparse_COLMAP_All_images.zip   — precomputed sparse COLMAP reconstruction
    images.bin                     — COLMAP camera poses
    cameras.bin                    — COLMAP camera intrinsics
    points3D.bin                   — COLMAP sparse points
    00750.bin                      — raw radar frame (Nx7 float32)

Output:
    merged_xyz  : np.ndarray (N, 3) — merged point cloud in COLMAP frame
    merged_rgb  : np.ndarray (N, 3) — colors, uint8
    Interactive 3D plot (plotly, opens in browser)

needed: 
pip install numpy plotly pycolmap scipy
python full_original_simple.py
"""

import os
import re
import glob
import struct
import zipfile
import tempfile
import shutil
import numpy as np
from pathlib import Path

# ── optional: set DATA_DIR if running from a different working directory ───────
DATA_DIR = os.path.dirname(os.path.abspath(__file__))

def p(fname):
    """Resolve a filename relative to DATA_DIR."""
    return os.path.join(DATA_DIR, fname)


# =============================================================================
# 1. Load sparse vision cloud from precomputed zip
# =============================================================================

def load_colmap_from_zip(zip_path):
    """Extract a COLMAP sparse model from zip and return (xyz, rgb, model_dir)."""
    td  = tempfile.TemporaryDirectory()
    tmp = Path(td.name)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp)

    # Handle nested subfolder inside zip
    model_dir = None
    for candidate in tmp.rglob("points3D.bin"):
        md = candidate.parent
        if (md / "cameras.bin").exists() and (md / "images.bin").exists():
            model_dir = md
            break
    if model_dir is None:
        raise RuntimeError(f"No valid COLMAP model found inside {zip_path}")

    # Ensure canonical filename
    std = model_dir / "points3D.bin"
    if not std.exists():
        shutil.copy2(next(model_dir.glob("points3D*.bin")), std)

    try:
        import pycolmap
        rec = pycolmap.Reconstruction(str(model_dir))
        xyz = np.array([pt.xyz   for pt in rec.points3D.values()], dtype=np.float64)
        rgb = np.array([pt.color for pt in rec.points3D.values()], dtype=np.uint8)
    except ImportError:
        # Fallback: read points3D.bin manually (no pycolmap needed)
        xyz, rgb = _read_points3D_bin(str(std))

    # Keep td alive until we're done with model_dir
    td._finalizer = lambda: None  # prevent early cleanup
    return xyz, rgb, str(model_dir), td


def _read_points3D_bin(path):
    """Minimal reader for COLMAP points3D.bin — fallback when pycolmap absent."""
    xyz_list, rgb_list = [], []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(8)                                      # point_id
            x, y, z = struct.unpack("<ddd", f.read(24))
            r, g, b = struct.unpack("<BBB", f.read(3))
            f.read(8)                                      # error
            track_len = struct.unpack("<Q", f.read(8))[0]
            f.read(8 * track_len)                          # track
            xyz_list.append([x, y, z])
            rgb_list.append([r, g, b])
    return np.array(xyz_list, dtype=np.float64), np.array(rgb_list, dtype=np.uint8)


print("Loading sparse vision cloud...")
xyz_vision, rgb_vision, model_dir, _td = load_colmap_from_zip(
    p("Sparse_COLMAP_All_images.zip")
)
print(f"  Vision cloud: {len(xyz_vision):,} points")


# =============================================================================
# 2. Load radar and align to COLMAP frame via camera poses
# =============================================================================

RADAR_BIN   = p("00750.bin")
IMAGES_BIN  = p("images.bin")
RADAR_FRAME = "00750"

# radar->camera axis rotation (View of Delft dataset convention)
R_RC = np.array([[0, -1,  0],
                 [0,  0, -1],
                 [1,  0,  0]], dtype=float)

# Embedded odometry centers for frames 00740-00772
# Used only to compute the metric->COLMAP scale via Umeyama
ODOM_CENTERS = {
    "00740": [-5.3049, -0.6993, -15.9738], "00741": [-5.8689, -0.7081, -15.9709],
    "00742": [-6.0697, -0.7102, -15.9616], "00743": [-6.5062, -0.7164, -15.9547],
    "00744": [-6.8688, -0.7227, -15.9583], "00745": [-7.1271, -0.7281, -15.9690],
    "00746": [-7.4109, -0.7343, -15.9819], "00747": [-7.7814, -0.7420, -15.9968],
    "00748": [-8.0346, -0.7454, -15.9907], "00749": [-8.4051, -0.7526, -16.0010],
    "00750": [-8.6420, -0.7578, -16.0124], "00751": [-8.9897, -0.7629, -16.0087],
    "00752": [-9.2208, -0.7677, -16.0172], "00753": [-9.5779, -0.7712, -15.9986],
    "00754": [-9.9815, -0.7710, -15.9429], "00755": [-10.2857, -0.7691, -15.8864],
    "00756": [-10.6336, -0.7642, -15.7995], "00757": [-11.1212, -0.7547, -15.6552],
    "00758": [-11.4528, -0.7467, -15.5446], "00759": [-12.0769, -0.7299, -15.3213],
    "00760": [-12.3053, -0.7218, -15.2231], "00761": [-12.7698, -0.7043, -15.0157],
    "00762": [-13.3473, -0.6773, -14.7140], "00763": [-13.6820, -0.6606, -14.5303],
    "00764": [-14.0090, -0.6436, -14.3453], "00765": [-14.5728, -0.6136, -14.0205],
    "00766": [-14.8714, -0.5968, -13.8411], "00767": [-15.1505, -0.5806, -13.6695],
    "00768": [-15.6128, -0.5499, -13.3526], "00769": [-15.8990, -0.5284, -13.1353],
    "00770": [-16.1776, -0.5067, -12.9177], "00771": [-16.6783, -0.4658, -12.5113],
    "00772": [-16.8600, -0.4481, -12.3399],
}


def qvec2R(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def read_images_bin(path):
    """Read COLMAP images.bin -> dict[frame_stem -> {R, t, C}]."""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4)                                      # image_id
            q  = struct.unpack("<4d", f.read(32))
            t  = struct.unpack("<3d", f.read(24))
            f.read(4)                                      # camera_id
            nm = b""
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                nm += ch
            npts = struct.unpack("<Q", f.read(8))[0]
            f.read(npts * 24)                              # 2D points
            R = qvec2R(q)
            t = np.array(t)
            out[nm.decode()] = dict(R=R, t=t, C=-R.T @ t)
    return out


def frame_stem(name):
    m = re.search(r"(\d+)", os.path.basename(name))
    return m.group(1) if m else os.path.splitext(os.path.basename(name))[0]


def umeyama_scale(src, dst):
    """Compute scale factor s such that dst ≈ s*R*src + t."""
    sm, dm   = src.mean(0), dst.mean(0)
    sc, dc   = src - sm, dst - dm
    U, D, Vt = np.linalg.svd((dc.T @ sc) / len(src))
    S        = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    s = np.trace(np.diag(D) @ S) / ((sc**2).sum() / len(src))
    return float(s)


print("Loading COLMAP camera poses...")
imgs        = read_images_bin(IMAGES_BIN)
imgs_by_num = {frame_stem(k): v for k, v in imgs.items()}
print(f"  {len(imgs)} registered images")

# Compute metric->COLMAP scale
common = sorted(set(imgs_by_num) & set(ODOM_CENTERS))
if len(common) < 3:
    raise RuntimeError(f"Only {len(common)} frames overlap with embedded odometry")
s = umeyama_scale(
    np.array([ODOM_CENTERS[k] for k in common]),
    np.array([imgs_by_num[k]["C"] for k in common]),
)
print(f"  metric->COLMAP scale: {s:.4f}  ({len(common)} frames used)")

# Place radar in COLMAP frame
if RADAR_FRAME not in imgs_by_num:
    raise KeyError(f"Frame {RADAR_FRAME} not in COLMAP model")

im      = imgs_by_num[RADAR_FRAME]
rad_xyz = np.fromfile(RADAR_BIN, dtype=np.float32).reshape(-1, 7)[:, :3].astype(np.float64)
p_cam   = (R_RC @ rad_xyz.T).T
xyz_radar_aligned = (im["R"].T @ ((s * p_cam).T - im["t"][:, None])).T
print(f"  Radar cloud: {len(xyz_radar_aligned):,} points aligned to COLMAP frame")

# Radar gets a fixed white color (no native color from radar sensor)
rgb_radar = np.full((len(xyz_radar_aligned), 3), 255, dtype=np.uint8)


# =============================================================================
# 3. Merge
# =============================================================================

merged_xyz = np.vstack([xyz_vision,       xyz_radar_aligned])
merged_rgb = np.vstack([rgb_vision,       rgb_radar        ])
print(f"\nMerged cloud: {len(merged_xyz):,} points "
      f"({len(xyz_vision):,} vision + {len(xyz_radar_aligned):,} radar)")


# =============================================================================
# 4. Visualize
# =============================================================================

try:
    import plotly.graph_objects as go

    MAX_VIS = 200_000
    if len(merged_xyz) > MAX_VIS:
        idx     = np.random.default_rng(0).choice(len(merged_xyz), MAX_VIS, replace=False)
        vis_xyz = merged_xyz[idx]
        vis_rgb = merged_rgb[idx]
        print(f"Subsampled to {MAX_VIS:,} points for visualization")
    else:
        vis_xyz = merged_xyz
        vis_rgb = merged_rgb

    colors = [f"rgb({r},{g},{b})" for r, g, b in vis_rgb]

    fig = go.Figure()

    # Vision — colored naturally
    n_vis = len(xyz_vision)
    vis_vision_mask = np.arange(len(vis_xyz))
    fig.add_trace(go.Scatter3d(
        x=vis_xyz[:, 0], y=vis_xyz[:, 1], z=vis_xyz[:, 2],
        mode="markers",
        marker=dict(size=1.5, color=colors),
        name=f"vision sparse ({len(xyz_vision):,} pts)",
    ))

    # Radar — highlighted in red so it stands out
    fig.add_trace(go.Scatter3d(
        x=xyz_radar_aligned[:, 0],
        y=xyz_radar_aligned[:, 1],
        z=xyz_radar_aligned[:, 2],
        mode="markers",
        marker=dict(size=4, color="red"),
        name=f"radar aligned ({len(xyz_radar_aligned):,} pts)",
    ))

    fig.update_layout(
        scene_aspectmode="data",
        legend=dict(itemsizing="constant"),
        title=f"Merged: {len(merged_xyz):,} pts  "
              f"({len(xyz_vision):,} vision + {len(xyz_radar_aligned):,} radar)",
    )
    fig.show()

except ImportError:
    print("plotly not installed — skipping visualization. pip install plotly")


# =============================================================================
# 5. Save merged cloud in COLMAP points3D.bin format
# =============================================================================

def write_points3D_bin(path, xyz, rgb):
    """Write xyz (N,3) float64 + rgb (N,3) uint8 as COLMAP points3D.bin."""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(xyz)))
        for i, (pt, c) in enumerate(zip(xyz, rgb), start=1):
            f.write(struct.pack("<Q", i))
            f.write(struct.pack("<ddd", *pt))
            f.write(struct.pack("<BBB", *c))
            f.write(struct.pack("<d", 0.0))   # reprojection error
            f.write(struct.pack("<Q", 0))     # track length = 0


out_dir = Path(DATA_DIR) / "merged_output" / "sparse" / "0"
out_dir.mkdir(parents=True, exist_ok=True)
shutil.copy(p("cameras.bin"), out_dir / "cameras.bin")
shutil.copy(IMAGES_BIN,       out_dir / "images.bin")
write_points3D_bin(out_dir / "points3D.bin", merged_xyz, merged_rgb)
print(f"\nSaved merged model to: {out_dir}")
print(f"  cameras.bin, images.bin, points3D.bin  ({len(merged_xyz):,} points)")