"""
dataset.py
==========
Converts the preprocessed point cloud (.npy arrays from preprocess.py)
into a 2D depth image representation for network training.

By default only the radar cloud is placed on the grid (radar-only mode).
When vision_mask_ratio is provided, vision points that fall within the
radar's ~120° forward FOV are also projected onto the same az/el grid,
giving the network 4 input channels instead of 2.

Grid layout:
    rows    = elevation bins  (H)
    cols    = azimuth bins    (W)
    ch 0    = normalised radar depth   (0 where no measurement)
    ch 1    = radar binary mask        (1 where we have a real radar return)
    ch 2    = normalised vision depth  (multimodal only; 0 outside FOV/empty)
    ch 3    = vision binary mask       (multimodal only)

The network's job: given the input channels, predict a completed single-channel
depth map for ALL grid cells.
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
from coords import cartesian_to_spherical, colmap_to_radar_sensor
from config import (RADAR_FRAME, MAX_INTERP_DIST, AZ_STEP, EL_STEP, AUG_NOISE_STD,
                    DEFAULT_MASK_RATIO, DEFAULT_SUPERVISE_KEPT, PRED_DEPTH_MIN)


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
    Wraps the radar (and optionally vision) point cloud as a single-sample
    2D depth image dataset on the radar sensor's az/el spherical grid.

    Radar-only mode (default, vision_mask_ratio=None):
        Input  (2, H, W): [radar_depth_norm, radar_mask]
        Target (1, H, W): radar_depth_norm (clean)
        Loss mask (1, H, W): held-out or all-observed radar cells

    Multimodal mode (vision_mask_ratio is not None):
        Vision points in the radar's ~120° forward FOV are projected into
        the same az/el grid. The network gets 4 input channels and predicts
        a single unified depth image supervised by both modalities.
        Input  (4, H, W): [radar_depth_norm, radar_mask,
                            vision_depth_norm, vision_mask]
        Target (2, H, W): [radar_depth_norm, vision_depth_norm]
        Loss mask (2, H, W): [radar_loss_mask, vision_loss_mask]

    At inference, predictions are only accepted within MAX_INTERP_DIST
    degrees of an observed radar return (regardless of mode), preventing
    extrapolation into empty angular regions.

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
    mask_ratio : float
        Fraction of observed radar cells to hold out as supervised targets.
        0.0 = self-supervised; 0.5 = hold out 50% as targets.
    supervise_kept : bool
        If True (and mask_ratio > 0), also compute loss on the kept cells.
    vision_mask_ratio : float | None
        None  = radar-only mode (default, backward-compatible).
        0.0   = project vision into grid as extra context; no vision loss.
        >0    = also hold out that fraction of vision cells as targets.
    """

    def __init__(self, processed_dir: str,
                 data_dir: str,
                 az_step: float = AZ_STEP,
                 el_step: float = EL_STEP,
                 augment: bool  = False,
                 max_interp_dist: float  = MAX_INTERP_DIST,
                 mask_ratio: float       = DEFAULT_MASK_RATIO,
                 supervise_kept: bool    = DEFAULT_SUPERVISE_KEPT,
                 vision_mask_ratio       = None):
        self.processed_dir    = Path(processed_dir)
        self.data_dir         = Path(data_dir)
        self.az_step          = az_step
        self.el_step          = el_step
        self.augment          = augment
        self.max_interp_dist  = max_interp_dist
        self.mask_ratio       = mask_ratio
        self.supervise_kept   = supervise_kept
        self.use_vision       = vision_mask_ratio is not None
        self.vision_mask_ratio = float(vision_mask_ratio) if vision_mask_ratio is not None else 0.0

        # ── Load radar raw data ───────────────────────────────────────────────
        radar_raw = np.load(self.processed_dir / "radar_raw.npy")    # (M, 7)
        scale     = float(np.load(self.processed_dir / "scale.npy"))

        # ── Get camera pose for frame 00750 ───────────────────────────────────
        imgs        = _read_images_bin(str(self.data_dir / "images.bin"))
        imgs_by_num = {_frame_stem(k): v for k, v in imgs.items()}
        if RADAR_FRAME not in imgs_by_num:
            raise KeyError(f"Frame {RADAR_FRAME} not found in images.bin")
        im = imgs_by_num[RADAR_FRAME]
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
              f"{int(mask_image.sum()):,} radar cells observed, "
              f"{n_near:,} predictable cells "
              f"(within {max_interp_dist}° of a return), "
              f"depth [{self.depth_min:.1f}, {self.depth_max:.1f}] m")

        # ── Optional: project vision cloud into the same az/el grid ──────────
        # Only vision points inside the radar's az/el bounding box and facing
        # forward (depth > 0) can be placed on the grid. Points outside the
        # radar FOV are not reachable by this representation and are still
        # merged in COLMAP frame at the output stage.
        self.vision_depth_norm  = None
        self.vision_mask_image  = None
        # Initialise to infinity so the proximity check in decode_prediction is safe
        # even when use_vision=False (all cells are "infinitely far" from vision obs).
        self.dist_to_vision_obs = np.full((self.H, self.W), np.inf, dtype=np.float32)

        if self.use_vision:
            vision_xyz    = np.load(self.processed_dir / "vision_xyz.npy")   # (N, 3) COLMAP
            vision_sensor = colmap_to_radar_sensor(vision_xyz, self.cam_R, self.cam_t, self.scale)
            vsph          = cartesian_to_spherical(vision_sensor)             # (N, 3) az,el,depth

            valid = (
                (vsph[:, 2] > 0) &
                (vsph[:, 0] >= self.az_min) & (vsph[:, 0] <= self.az_max) &
                (vsph[:, 1] >= self.el_min) & (vsph[:, 1] <= self.el_max)
            )
            vsph = vsph[valid]

            vdepth_img = np.zeros((self.H, self.W), dtype=np.float32)
            vmask_img  = np.zeros((self.H, self.W), dtype=np.float32)
            vcell      = [[[] for _ in range(self.W)] for _ in range(self.H)]

            vai = np.clip(((vsph[:, 0] - self.az_min) / az_step).astype(int), 0, self.W - 1)
            vei = np.clip(((vsph[:, 1] - self.el_min) / el_step).astype(int), 0, self.H - 1)

            for i in range(len(vsph)):
                vcell[vei[i]][vai[i]].append(vsph[i, 2])

            for row in range(self.H):
                for col in range(self.W):
                    if vcell[row][col]:
                        vdepth_img[row, col] = float(np.median(vcell[row][col]))
                        vmask_img[row, col]  = 1.0

            # Normalise by the same depth_max used for radar so both modalities
            # are on the same [0, 1] scale; clip in case vision is slightly deeper.
            self.vision_depth_norm = np.clip(
                vdepth_img / (self.depth_max + 1e-8), 0.0, 1.0
            ) * vmask_img
            self.vision_mask_image = vmask_img

            n_v = int(vmask_img.sum())
            print(f"  Vision in radar FOV: {int(valid.sum()):,} pts → "
                  f"{n_v:,} occupied cells "
                  f"({100 * n_v / (self.H * self.W):.1f}%)")

            # Precompute per-cell distance to nearest vision observation.
            # Used at inference to expand predictions beyond radar-only proximity.
            if n_v > 0:
                vobs_ei, vobs_ai = np.where(vmask_img > 0)
                vobs_pts  = np.column_stack([vobs_ai * az_step, vobs_ei * el_step])
                all_ei_v, all_ai_v = np.mgrid[0:self.H, 0:self.W]
                all_pts_v = np.column_stack([all_ai_v.ravel() * az_step,
                                              all_ei_v.ravel() * el_step])
                vdists, _ = cKDTree(vobs_pts).query(all_pts_v, k=1)
                self.dist_to_vision_obs = vdists.reshape(self.H, self.W).astype(np.float32)

                n_total = int(
                    ((self.mask_image == 0) & (vmask_img == 0) &
                     ((self.dist_to_obs   <= max_interp_dist) |
                      (self.dist_to_vision_obs <= max_interp_dist))).sum()
                )
                print(f"  Predictable with vision proximity: {n_total:,} cells")

    # -------------------------------------------------------------------------

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        """
        Returns
        -------
        Radar-only mode (use_vision=False):
            inp       : (2, H, W) — [radar_depth_norm, radar_mask]
            target    : (1, H, W) — clean radar_depth_norm
            loss_mask : (1, H, W) — cells to supervise

        Multimodal mode (use_vision=True):
            inp       : (4, H, W) — [radar_depth_norm, radar_mask,
                                      vision_depth_norm, vision_mask]
            target    : (2, H, W) — [clean_radar_depth, clean_vision_depth]
            loss_mask : (2, H, W) — [radar_loss_mask, vision_loss_mask]
                        ch 0: radar held-out (or all-observed if mask_ratio==0)
                        ch 1: vision held-out (zeros if vision_mask_ratio==0)
        """
        depth = self.depth_norm.copy()   # (H, W) normalised radar depth
        mask  = self.mask_image.copy()   # (H, W) radar binary mask

        # ── Radar channels ────────────────────────────────────────────────────
        if self.mask_ratio > 0:
            obs_idx   = np.flatnonzero(mask)
            n_hold    = max(1, int(len(obs_idx) * self.mask_ratio))
            held_flat = np.random.choice(obs_idx, n_hold, replace=False)

            held_mask   = np.zeros_like(mask)
            held_mask.flat[held_flat] = 1.0

            input_mask        = mask - held_mask
            depth_input       = depth * input_mask
            radar_loss_mask   = mask if self.supervise_kept else held_mask

            if self.augment:
                noise = np.random.normal(0, AUG_NOISE_STD, depth_input.shape).astype(np.float32)
                depth_input = depth_input + noise * input_mask

            radar_inp = np.stack([depth_input, input_mask], axis=0)
        else:
            if self.augment:
                noise = np.random.normal(0, AUG_NOISE_STD, depth.shape).astype(np.float32)
                depth = depth + noise * mask
            radar_inp       = np.stack([depth, mask], axis=0)
            radar_loss_mask = mask

        # ── Vision channels (multimodal only) ────────────────────────────────
        if self.use_vision:
            vdepth = self.vision_depth_norm.copy()   # (H, W)
            vmask  = self.vision_mask_image.copy()   # (H, W)

            vobs_idx = np.flatnonzero(vmask)
            if self.vision_mask_ratio > 0 and len(vobs_idx) > 0:
                n_vhold    = max(1, int(len(vobs_idx) * self.vision_mask_ratio))
                vheld_flat = np.random.choice(vobs_idx, n_vhold, replace=False)

                vheld_mask   = np.zeros_like(vmask)
                vheld_mask.flat[vheld_flat] = 1.0

                vinput_mask  = vmask - vheld_mask
                vdepth_input = vdepth * vinput_mask

                if self.augment:
                    vnoise = np.random.normal(0, AUG_NOISE_STD, vdepth_input.shape).astype(np.float32)
                    vdepth_input = vdepth_input + vnoise * vinput_mask

                vision_inp       = np.stack([vdepth_input, vinput_mask], axis=0)
                vision_loss_mask = vheld_mask
            else:
                # Context-only (vision_mask_ratio=0) or no in-FOV vision cells:
                # pass full vision as input, apply no vision prediction loss.
                vision_inp       = np.stack([vdepth, vmask], axis=0)
                vision_loss_mask = np.zeros_like(vmask)

            inp       = np.concatenate([radar_inp, vision_inp], axis=0)    # (4, H, W)
            target    = np.stack([self.depth_norm,
                                  self.vision_depth_norm], axis=0)         # (2, H, W)
            loss_mask = np.stack([radar_loss_mask, vision_loss_mask], axis=0)  # (2, H, W)
        else:
            inp       = radar_inp                        # (2, H, W)
            target    = self.depth_norm[np.newaxis]      # (1, H, W)
            loss_mask = radar_loss_mask[np.newaxis]      # (1, H, W)

        return (torch.from_numpy(inp.astype(np.float32)),
                torch.from_numpy(target.astype(np.float32)),
                torch.from_numpy(loss_mask.astype(np.float32)))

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

        # In multimodal mode expand proximity to include vision observations so the
        # network can fill gaps between vision cells too. Cells already occupied by
        # either sensor are excluded to avoid adding near-duplicate points.
        if self.use_vision:
            proximity_mask = ((self.dist_to_obs        <= self.max_interp_dist) |
                              (self.dist_to_vision_obs <= self.max_interp_dist))
            not_observed   = (self.mask_image == 0) & (self.vision_mask_image == 0)
        else:
            proximity_mask = self.dist_to_obs <= self.max_interp_dist
            not_observed   = self.mask_image == 0

        new_mask = (
            not_observed &
            (pred_depth > PRED_DEPTH_MIN) &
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