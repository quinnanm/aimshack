"""
dataset.py
==========
Converts the preprocessed radar point cloud (.npy arrays from preprocess.py)
into a 2D depth image representation for network training.

Only the radar cloud is used in spherical space — this is the sensor frame
where azimuth/elevation/depth is physically meaningful. Vision points are
merged back in at the final output stage in train.py.

Grid layout:
    rows    = elevation bins
    cols    = azimuth bins
    channel 0 = normalised depth  (0 where no measurement)
    channel 1 = binary mask       (1 where we have a real measurement)

The network's job: given channels [depth, mask] as input, predict a
completed depth map for ALL grid cells.
At inference, only cells within MAX_INTERP_DIST degrees of a real radar
return are used — this prevents the network from extrapolating into empty
angular regions where there is no real surface evidence.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import struct
import re
from scipy.spatial import cKDTree

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coords import cartesian_to_spherical


# Maximum angular distance (degrees) from a real radar return
# within which we trust the network's predictions.
# Cells farther than this are discarded at inference time.
MAX_INTERP_DIST = 3.0


# =============================================================================
# Helpers to read COLMAP images.bin
# =============================================================================

def _qvec2R(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def _read_images_bin(path: str) -> dict:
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


def _frame_stem(name: str) -> str:
    m = re.search(r"(\d+)", name)
    return m.group(1) if m else name


# =============================================================================
# Dataset
# =============================================================================

class DepthImageDataset(Dataset):
    """
    Wraps the radar point cloud as a single-sample 2D depth image dataset.

    The radar cloud is converted to the sensor's spherical frame
    (azimuth, elevation, depth) and binned onto a regular grid.
    The network learns to complete this sparse depth image.

    At inference, predictions are only accepted within MAX_INTERP_DIST
    degrees of an observed radar return, preventing extrapolation into
    empty angular regions.

    Parameters
    ----------
    processed_dir : str
        Output directory from preprocess.py (contains .npy arrays)
    data_dir : str
        Raw data directory containing images.bin (needed for camera pose)
    az_step : float
        Azimuth grid resolution in degrees (default 1.0)
    el_step : float
        Elevation grid resolution in degrees (default 1.0)
    augment : bool
        If True, apply random noise augmentation during training
    max_interp_dist : float
        Maximum angular distance (degrees) from a real return to trust
        network predictions. Default: MAX_INTERP_DIST (3.0)
    """

    def __init__(self, processed_dir: str,
                 data_dir: str,
                 az_step: float = 1.0,
                 el_step: float = 1.0,
                 augment: bool  = False,
                 max_interp_dist: float = MAX_INTERP_DIST):
        self.processed_dir   = Path(processed_dir)
        self.data_dir        = Path(data_dir)
        self.az_step         = az_step
        self.el_step         = el_step
        self.augment         = augment
        self.max_interp_dist = max_interp_dist

        # ── Load radar raw data ───────────────────────────────────────────────
        radar_raw = np.load(self.processed_dir / "radar_raw.npy")    # (M, 7)
        scale     = float(np.load(self.processed_dir / "scale.npy"))

        # ── Get camera pose for frame 00750 ───────────────────────────────────
        imgs        = _read_images_bin(str(self.data_dir / "images.bin"))
        imgs_by_num = {_frame_stem(k): v for k, v in imgs.items()}
        if "00750" not in imgs_by_num:
            raise KeyError("Frame 00750 not found in images.bin")
        im = imgs_by_num["00750"]
        self.cam_R = im["R"]
        self.cam_t = im["t"]
        self.scale = scale

        # ── Convert radar to spherical (sensor frame only) ────────────────────
        radar_sensor = radar_raw[:, :3].astype(np.float64)
        sph          = cartesian_to_spherical(radar_sensor)   # (M, 3)

        self.az_all    = sph[:, 0]
        self.el_all    = sph[:, 1]
        self.depth_all = sph[:, 2]

        print(f"  Radar: {len(radar_sensor)} pts")
        print(f"  az range  : [{self.az_all.min():.1f}, {self.az_all.max():.1f}] deg")
        print(f"  el range  : [{self.el_all.min():.1f}, {self.el_all.max():.1f}] deg")
        print(f"  depth range: [{self.depth_all.min():.1f}, {self.depth_all.max():.1f}] m")

        # ── Build az/el grid ──────────────────────────────────────────────────
        self.az_min = self.az_all.min()
        self.az_max = self.az_all.max()
        self.el_min = self.el_all.min()
        self.el_max = self.el_all.max()

        az_bins = np.arange(self.az_min, self.az_max + az_step, az_step)
        el_bins = np.arange(self.el_min, self.el_max + el_step, el_step)
        self.H  = len(el_bins)
        self.W  = len(az_bins)

        # Populate depth image: median depth per cell
        depth_image = np.zeros((self.H, self.W), dtype=np.float32)
        mask_image  = np.zeros((self.H, self.W), dtype=np.float32)
        cell_depths = [[[] for _ in range(self.W)] for _ in range(self.H)]

        ai = np.clip(((self.az_all - self.az_min) / az_step).astype(int), 0, self.W-1)
        ei = np.clip(((self.el_all - self.el_min) / el_step).astype(int), 0, self.H-1)

        for i in range(len(sph)):
            cell_depths[ei[i]][ai[i]].append(self.depth_all[i])

        for row in range(self.H):
            for col in range(self.W):
                if cell_depths[row][col]:
                    depth_image[row, col] = float(np.median(cell_depths[row][col]))
                    mask_image[row, col]  = 1.0

        self.depth_min   = float(depth_image[mask_image > 0].min())
        self.depth_max   = float(depth_image[mask_image > 0].max())
        self.depth_image = depth_image
        self.mask_image  = mask_image
        self.depth_norm  = (depth_image / (self.depth_max + 1e-8)) * mask_image

        # ── Precompute proximity mask for inference ───────────────────────────
        # For each grid cell, distance to nearest observed cell in az/el space
        obs_ei, obs_ai = np.where(mask_image > 0)
        obs_pts        = np.column_stack([obs_ai * az_step, obs_ei * el_step])
        tree           = cKDTree(obs_pts)

        all_ei, all_ai = np.mgrid[0:self.H, 0:self.W]
        all_pts        = np.column_stack([all_ai.ravel() * az_step,
                                          all_ei.ravel() * el_step])
        dists, _       = tree.query(all_pts, k=1)
        self.dist_to_obs = dists.reshape(self.H, self.W).astype(np.float32)

        n_near = int(((mask_image == 0) &
                      (self.dist_to_obs <= max_interp_dist)).sum())

        print(f"DepthImageDataset: grid {self.H}x{self.W}, "
              f"{int(mask_image.sum()):,} observed, "
              f"{n_near:,} predictable cells "
              f"(within {max_interp_dist}° of a return), "
              f"depth [{self.depth_min:.1f}, {self.depth_max:.1f}] m")

    # -------------------------------------------------------------------------

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        """
        Returns
        -------
        input_tensor : (2, H, W) float32 — [norm_depth, mask]
        target_tensor: (1, H, W) float32 — norm_depth
        mask_tensor  : (1, H, W) float32 — 1 where measurement exists
        """
        depth = self.depth_norm.copy()
        mask  = self.mask_image.copy()

        if self.augment:
            noise = np.random.normal(0, 0.005, depth.shape).astype(np.float32)
            depth = depth + noise * mask

        inp    = np.stack([depth, mask], axis=0)
        target = depth[np.newaxis]
        mask_t = mask[np.newaxis]

        return (torch.from_numpy(inp),
                torch.from_numpy(target),
                torch.from_numpy(mask_t))

    # -------------------------------------------------------------------------

    def decode_prediction(self, pred_norm: np.ndarray) -> np.ndarray:
        """
        Convert normalised predicted depth image to spherical points
        in the radar sensor frame.

        Only returns cells that are:
          1. Not already observed
          2. Within max_interp_dist degrees of a real radar return
          3. Have predicted depth within the observed depth range

        Parameters
        ----------
        pred_norm : (H, W) or (1, H, W) float — network output, normalised

        Returns
        -------
        sph : (M, 3) float — az [deg], el [deg], depth [metres]
              Returns empty (0, 3) array if no valid predictions.
        """
        if pred_norm.ndim == 3:
            pred_norm = pred_norm[0]

        pred_depth = pred_norm * self.depth_max

        # Clip to observed depth range — reject out-of-range extrapolations
        pred_depth = np.clip(pred_depth, self.depth_min, self.depth_max)

        # Only unobserved cells within max_interp_dist of a real return
        proximity_mask = self.dist_to_obs <= self.max_interp_dist
        new_mask = (
            (self.mask_image == 0) &
            (pred_depth > 0.01) &
            proximity_mask
        )

        ei, ai  = np.where(new_mask)
        if len(ei) == 0:
            print("  Warning: no valid predictions after proximity filter")
            return np.zeros((0, 3), dtype=np.float64)

        az_new  = self.az_min + ai * self.az_step
        el_new  = self.el_min + ei * self.el_step
        dep_new = pred_depth[ei, ai]

        return np.column_stack([az_new, el_new, dep_new])

    # -------------------------------------------------------------------------

    def get_observed_spherical(self) -> np.ndarray:
        """Return observed grid cells as (az, el, depth) in sensor frame."""
        ei, ai = np.where(self.mask_image > 0)
        az  = self.az_min + ai * self.az_step
        el  = self.el_min + ei * self.el_step
        dep = self.depth_image[ei, ai]
        return np.column_stack([az, el, dep])