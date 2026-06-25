# AIMS 2026 Hackathon — Multimodal 3D Reconstruction

Point cloud completion from sparse vision (SfM) and radar data.  
**Goal:** given a sparse merged point cloud from camera images + RF radar, generate a denser point cloud that minimises Chamfer Distance to a held-out ground truth.

---

## Installation

```bash
pip install torch numpy scipy plotly pycolmap
```

`plyfile` is optional — only needed if loading a dense MVS `.ply` file:
```bash
pip install plyfile
```

> **Apple Silicon:** `pycolmap` installs via the standard index. If you hit issues, the pipeline has a manual fallback reader that doesn't require it.

---

## Repository Structure

```
organized/
├── data/                          # Raw input files (not committed)
│   ├── 00750.bin                  # Radar frame (430 pts, Nx7 float32)
│   ├── cameras.bin                # COLMAP camera intrinsics
│   ├── images.bin                 # COLMAP camera poses (33 frames)
│   └── Sparse_COLMAP_All_images.zip  # Precomputed sparse SfM reconstruction
│
├── network/                       # Neural network pipeline
│   ├── dataset.py                 # Converts radar cloud to 2D depth image
│   ├── models.py                  # Network architectures (swap to experiment)
│   ├── train.py                   # Training + inference entry point
│   └── evaluate.py                # Chamfer Distance evaluation
│
├── processed/                     # Generated outputs (gitignored)
│   ├── vision_xyz.npy             # Sparse vision cloud (N, 3) float64
│   ├── vision_rgb.npy             # Vision point colors (N, 3) uint8
│   ├── radar_xyz.npy              # Aligned radar cloud (M, 3) float64
│   ├── radar_raw.npy              # Raw radar data (M, 7) float32
│   ├── merged_xyz.npy             # Vision + radar merged (N+M, 3)
│   ├── merged_rgb.npy             # Merged colors (N+M, 3)
│   ├── scale.npy                  # metric->COLMAP scale factor
│   ├── colmap_output/sparse/0/    # Baseline COLMAP model for submission
│   ├── checkpoints/               # Saved model weights
│   ├── generated_xyz.npy          # New points from network (K, 3)
│   ├── generated_full_xyz.npy     # Merged + generated (N+M+K, 3)
│   └── submission/sparse/0/       # Network output COLMAP model
│
├── config.py                      # Central constants (radar frame, grid resolution,
│                                  #   training defaults, etc.) — edit here, not in code
├── coords.py                      # Coordinate math (Cartesian <-> spherical,
│                                  #   radar sensor <-> COLMAP world frame)
├── preprocess.py                  # Load raw files, align radar, save .npy arrays
├── export.py                      # Write COLMAP points3D.bin for submission
├── visualize.py                   # Interactive 3D point cloud viewer
└── original_stuff_for_reference/  # Original hackathon notebook + simple script
```

---

## Configuration

All tunable constants live in [`config.py`](config.py). Change a value there and it propagates everywhere — no hunting through individual scripts.

| Constant | Default | Description |
|---|---|---|
| `RADAR_FRAME` | `"00750"` | Frame number of the radar `.bin` file |
| `MAX_INTERP_DIST` | `3.0` | Max angular distance (°) from a real radar return within which predictions are accepted |
| `AZ_STEP` | `1.0` | Azimuth grid resolution (degrees) |
| `EL_STEP` | `1.0` | Elevation grid resolution (degrees) |
| `AUG_NOISE_STD` | `0.005` | Std of Gaussian noise added to depth input during training |
| `RCS_CLUTTER_THRESHOLD` | `-35.0` | dBsm; returns below this are likely clutter (not yet wired in) |
| `DEFAULT_MODEL` | `"unet_small"` | Network architecture used when `--model` is not specified |
| `DEFAULT_EPOCHS` | `500` | Default training epochs |
| `DEFAULT_LR` | `1e-3` | Default learning rate |
| `DEFAULT_LAMBDA_SMOOTH` | `0.01` | Total-variation smoothness loss weight |
| `DEFAULT_PRINT_EVERY` | `50` | Print loss every N epochs |
| `DEFAULT_SAVE_EVERY` | `100` | Save periodic checkpoint every N epochs |
| `VIZ_MAX_PTS` | `200 000` | Subsample clouds larger than this for Plotly rendering |

---

## Module Descriptions

### `coords.py`
Pure numpy coordinate math. No I/O.
- `cartesian_to_spherical(xyz)` — convert to (azimuth°, elevation°, range)
- `spherical_to_cartesian(sph)` — inverse
- `radar_to_colmap(xyz, cam_R, cam_t, scale)` — radar sensor → COLMAP world frame
- `colmap_to_radar_sensor(xyz, cam_R, cam_t, scale)` — inverse
- `umeyama_scale(src, dst)` — estimate scale between two point sets
- `compute_scale_from_poses(imgs_by_num)` — metric→COLMAP scale from odometry

Run self-tests:
```bash
python coords.py
# Spherical round-trip max error : ~0  PASS
# Radar<->COLMAP round-trip error: ~0  PASS
```

### `preprocess.py`
Loads raw files, aligns radar to COLMAP frame, saves `.npy` arrays and baseline COLMAP model.

### `export.py`
Writes `points3D.bin` + `cameras.bin` + `images.bin` in COLMAP format for evaluation/submission. Called by `preprocess.py` (baseline) and `train.py` (network output).

### `visualize.py`
Interactive 3D plotly viewer. Accepts any number of named point clouds including extra overlays (e.g. network output).

### `network/dataset.py`
Converts the radar cloud to a 2D depth image in spherical space (azimuth × elevation grid, depth as pixel value). Only radar is used in spherical space — the radar sensor frame is the only frame where az/el/depth is physically meaningful. Vision is merged back in COLMAP frame at the end.

At inference, predictions are filtered to only cells within `MAX_INTERP_DIST` degrees (default `3.0`, set in `config.py`) of a real radar return, preventing the network from extrapolating into empty angular regions.

### `network/models.py`
Three architectures, all with the same interface `(B, 2, H, W) → (B, 1, H, W)`:

| Name | Description | Params |
|------|-------------|--------|
| `simple_cnn` | Plain conv encoder-decoder, no skip connections. Fast sanity check. | ~200K |
| `unet_small` | Lightweight U-Net, 3 levels, 32-128 channels. **Default.** | ~1.9M |
| `unet_deep` | Deeper U-Net, 4 levels, 64-512 channels. More capacity, slower. | ~14M |

### `network/train.py`
Self-supervised training: the network learns to reproduce observed radar depth values (masked MSE loss) with a spatial smoothness regulariser (total variation). At inference, it predicts depth for unobserved cells near the radar returns.

### `network/evaluate.py`
Computes symmetric Chamfer Distance:
```
CD(A, B) = mean_a(min_b ||a-b||²) + mean_b(min_a ||b-a||²)
```
Reports accuracy (A→B), completeness (B→A), and nearest-neighbour statistics.

---

## Usage

All commands run from `organized/`.

### Step 1 — Preprocess (run once)

```bash
python preprocess.py --data_dir data --out_dir processed
```

Reads raw files from `data/`, saves `.npy` arrays and baseline COLMAP model to `processed/`.

### Step 2 — Verify coordinates

```bash
python coords.py
```

Both round-trip tests should print `PASS` before training.

### Step 3 — Visualize baseline

```bash
python visualize.py --processed_dir processed --clouds vision radar
```

Options:
```
--clouds vision radar merged    # which baseline clouds to show
--extra path.npy:Name:color     # overlay additional clouds (e.g. network output)
--max_pts 200000                # subsample large clouds for rendering
```

### Step 4 — Train network

```bash
python network/train.py \
    --processed_dir processed \
    --data_dir data \
    --out_dir processed \
    --model unet_small \
    --epochs 500 \
    --lambda_smooth 0.01
```

Key options:
```
--model         simple_cnn | unet_small | unet_deep
--epochs        number of training epochs (default: 500)
--lr            learning rate (default: 1e-3)
--lambda_smooth smoothness regularisation weight (default: 0.01)
--az_step       azimuth grid resolution in degrees (default: 1.0)
--el_step       elevation grid resolution in degrees (default: 1.0)
--save_every    save checkpoint every N epochs (default: 100)
```

Outputs saved to `processed/`:
- `checkpoints/unet_small_best.pt` — best weights during training
- `generated_xyz.npy` — new points predicted by network
- `generated_full_xyz.npy` — original merged cloud + new points
- `submission/sparse/0/` — COLMAP model ready for evaluation

### Step 5 — Inference from checkpoint (no retraining)

```bash
python network/train.py \
    --processed_dir processed \
    --data_dir data \
    --out_dir processed \
    --model unet_small \
    --inference_only
```

Automatically loads `processed/checkpoints/unet_small_best.pt`.

To use a specific checkpoint:
```bash
python network/train.py \
    --processed_dir processed \
    --data_dir data \
    --out_dir processed \
    --model unet_small \
    --inference_only \
    --resume processed/checkpoints/unet_small_epoch0300.pt
```

### Step 6 — Evaluate

```bash
# Compare network output against baseline merged cloud
python network/evaluate.py \
    --pred processed/generated_full_xyz.npy \
    --ref  processed/merged_xyz.npy

# Compare multiple predictions at once
python network/evaluate.py \
    --pred processed/generated_full_xyz.npy other_pred.npy \
    --ref  processed/merged_xyz.npy
```

### Step 7 — Visualize network output

```bash
python visualize.py \
    --processed_dir processed \
    --clouds vision radar \
    --extra processed/generated_xyz.npy:Generated:blue
```

### Export a custom cloud for submission

```bash
python export.py \
    --xyz processed/generated_full_xyz.npy \
    --cameras data/cameras.bin \
    --images  data/images.bin \
    --out_dir my_submission/sparse/0
```

---

## Network Architecture (default: `unet_small`)

The problem is framed as **2D depth image completion in radar spherical space**:

```
radar cloud (430 pts)
        ↓
cartesian_to_spherical()
        ↓
2D depth image (az × el grid, ~32×147 cells, 7% occupied)
        ↓
U-Net: (2, H, W) → (1, H, W)
  input ch 0: normalised depth (0 where unobserved)
  input ch 1: binary mask (1 where observed)
        ↓
predicted depth image (all cells)
        ↓
proximity filter (only cells within 3° of a real return)
depth clip (only depths within observed range)
        ↓
spherical_to_cartesian() → sensor Cartesian
        ↓
radar_to_colmap() → COLMAP world frame
        ↓
vstack with vision + radar → final output cloud
```

**Loss:**
```
L = masked_MSE(pred, target, mask) + λ * total_variation(pred)
```
- `masked_MSE`: reproduces known radar depth values (self-supervised signal)
- `total_variation`: spatial smoothness regulariser (λ=0.01 default)

**Why spherical space?** Radar returns have natural structure in (az, el, depth) — nearby directions at similar depth belong to the same surface. A CNN can exploit this local structure to interpolate plausible depths between real returns, something that is much harder in raw Cartesian XYZ where sensor geometry is tangled with scene geometry.

---

## `.gitignore` suggestion

```
processed/
__pycache__/
*.pyc
.DS_Store
data/
```

The `data/` directory contains large binary files from the hackathon dataset and should not be committed.