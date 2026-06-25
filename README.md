# AIMS 2026 Hackathon — Multimodal 3D Reconstruction

Point cloud completion from sparse vision (SfM) and radar data.  
**Goal:** given a sparse merged point cloud from camera images + RF radar, generate a denser point cloud that minimises Chamfer Distance to a held-out ground truth.

---

## Contents

- [Installation](#installation)
- [Quick Start (Recommended Workflows)](#quick-start-recommended-workflows)
- [Repository Structure](#repository-structure)
- [Configuration](#configuration)
- [Module Descriptions](#module-descriptions)
- [Step-by-Step Usage](#usage)
- [Network Architecture](#network-architecture)

---

## Installation

```bash
pip install torch numpy scipy plotly pycolmap
```

`transformers`, `pillow`, and `torchvision` are required for vision densification with Depth Anything v2:
```bash
pip install transformers pillow torchvision
```

`plyfile` is optional — only needed if loading a dense MVS `.ply` file:
```bash
pip install plyfile
```

> **Apple Silicon:** `pycolmap` installs via the standard index. If you hit issues, the pipeline has a manual fallback reader that doesn't require it.

---

## Quick Start (Recommended Workflows)

**Start with Option 1.** Option 2 (dual model) is also recommended when you have the camera JPEG images available and want maximum point coverage.

### Option 1 — Radar supervised (recommended)

Trains a U-Net with self-attention to interpolate between sparse radar returns in spherical space, then merges new points into the vision+radar baseline cloud.

```bash
# Preprocess (run once)
python preprocess.py --data_dir data --out_dir processed

# Train  (mask_ratio=0.3, lambda_smooth=0.001, max_interp_dist=5.0 are now defaults)
python network/train.py \
    --processed_dir processed \
    --data_dir data \
    --out_dir processed \
    --model unet_attn \
    --epochs 500

# Visualize
python visualize.py \
    --processed_dir processed \
    --clouds vision radar \
    --extra processed/generated_xyz.npy:Generated:blue

# Evaluate (proxy metric — organiser GT is held out)
python network/evaluate.py \
    --pred processed/generated_full_xyz.npy \
    --ref  processed/merged_xyz.npy

# Submission → processed/submission/sparse/0/
```

### Option 2 — Dual model: radar supervised + Depth Anything vision (also recommended)

Extends Option 1 by also densifying all 33 camera images with Depth Anything v2. The final submission merges radar-predicted new points with dense vision points.

```bash
# Preprocess (run once)
python preprocess.py --data_dir data --out_dir processed

# Train radar model  (sweep-tuned defaults apply automatically)
python network/train.py \
    --processed_dir processed \
    --data_dir data \
    --out_dir processed \
    --model unet_attn \
    --epochs 500

# Extract camera images (one-time)
unzip data/All_images.zip -d data/

# Install vision dependencies (one-time)
pip install transformers pillow torchvision

# Run Depth Anything densification and build dual submission
python network/densify_vision.py \
    --processed_dir processed \
    --data_dir data \
    --images_dir data/All_images \
    --radar_xyz processed/generated_xyz.npy

# Visualize dual output
python visualize.py \
    --processed_dir processed \
    --clouds vision radar \
    --extra processed/generated_xyz.npy:RadarNew:blue \
    --extra processed/vision_dense_xyz.npy:VisionDense:green

# Evaluate
python network/evaluate.py \
    --pred processed/dual_model_xyz.npy \
    --ref  processed/merged_xyz.npy

# Submission → processed/dual_submission/sparse/0/
```

---

## Repository Structure

```
organized/
├── data/                          # Raw input files (not committed)
│   ├── 00750.bin                  # Radar frame (430 pts, Nx7 float32)
│   ├── cameras.bin                # COLMAP camera intrinsics
│   ├── images.bin                 # COLMAP camera poses (33 frames)
│   ├── Sparse_COLMAP_All_images.zip  # Precomputed sparse SfM reconstruction
│   ├── All_images.zip             # 33 camera JPEGs (00740.jpg–00772.jpg) — needed for
│   │                              #   Depth Anything densification (Option 2)
│   └── All_images/                # Extracted from All_images.zip (run: unzip data/All_images.zip -d data/)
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

**Dataset / sensor**

| Constant | Default | Description |
|---|---|---|
| `RADAR_FRAME` | `"00750"` | Frame number of the radar `.bin` file |
| `RCS_CLUTTER_THRESHOLD` | `-35.0` | dBsm; returns below this are likely clutter (not yet wired in) |

**Spherical grid**

| Constant | Default | Description |
|---|---|---|
| `AZ_STEP` | `1.0` | Azimuth grid resolution (degrees) |
| `EL_STEP` | `1.0` | Elevation grid resolution (degrees) |
| `MAX_INTERP_DIST` | `5.0` | Max angular distance (°) from a real return within which network predictions are accepted at inference. Sweep result: 3°→5° adds ~480 pts at minimal quality cost. |

**Training**

| Constant | Default | Description |
|---|---|---|
| `DEFAULT_MODEL` | `"unet_attn"` | Network architecture used when `--model` is not specified |
| `DEFAULT_LOSS` | `"huber"` | Training data loss: `"mse"` or `"huber"`. Huber beats MSE by 65% on val_mse (sweep result). Validation always uses MSE regardless, so runs are comparable. |
| `HUBER_DELTA` | `0.02` | Huber threshold in normalised depth units (~1.6 m at depth_max≈80 m). Below delta: L2 behaviour. Above: L1 (linear). Sweep result: 0.02 best across [0.02, 0.05, 0.1, 0.2, 0.5]. |
| `DEFAULT_EPOCHS` | `500` | Training epochs |
| `DEFAULT_LR` | `1e-3` | Adam learning rate |
| `DEFAULT_LAMBDA_SMOOTH` | `0.001` | Total-variation smoothness loss weight. Sweep result: 0.01→0.001; heavy smoothing prevents fitting sharp depth edges between objects. |
| `DEFAULT_MASK_RATIO` | `0.3` | Fraction of observed cells held out as supervised targets (sweep result: 0.3 best; 0 = self-supervised) |
| `DEFAULT_SUPERVISE_KEPT` | `False` | Also compute loss on kept (input) cells when masking |
| `AUG_NOISE_STD` | `0.005` | Std of Gaussian depth noise added to input during training |
| `PRED_DEPTH_MIN` | `0.01` | Minimum normalised predicted depth accepted at inference (rejects near-zero outputs) |
| `ATTN_NUM_HEADS` | `8` | Multi-head attention heads in `unet_attn` bottleneck |
| `DEFAULT_PRINT_EVERY` | `50` | Print loss every N epochs |
| `DEFAULT_SAVE_EVERY` | `100` | Save periodic checkpoint every N epochs |
| `EARLY_STOP_PATIENCE` | `50` | Stop if the tracked metric (val_mse supervised; total loss self-supervised) doesn't improve for this many epochs. 0 = disabled |

**Vision densification**

| Constant | Default | Description |
|---|---|---|
| `DEPTH_MODEL_ID` | `"depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"` | HuggingFace model ID; ~97 MB download on first run. Swap to `-Large-hf` for higher quality |
| `DEPTH_VOXEL_SIZE` | `0.10` | Voxel cell side length (COLMAP units ≈ 10 cm) for per-image and global deduplication |
| `DEPTH_MAX_RANGE` | `80.0` | Clip depth predictions beyond this many metres (removes sky, far background) |
| `DEPTH_BORDER_PX` | `10` | Ignore depth within this many pixels of image edges (border pixels have systematic errors) |
| `DEPTH_MIN_ANCHORS` | `5` | Min SfM anchor points visible in an image to fit the depth scale; skip image if fewer |

**Multimodal training**

| Constant | Default | Description |
|---|---|---|
| `LAMBDA_RADAR` | `1.0` | Loss weight applied to radar held-out cells in multimodal training |
| `LAMBDA_VISION` | `0.5` | Loss weight applied to vision held-out cells in multimodal training (lower because vision is already denser and radar completion is the primary objective) |
| `OUTLIER_3D_MAX_DIST` | `3.0` | Drop predicted points farther than this (COLMAP units ≈ metres) from the nearest reference point at inference. 0 = disabled |

**Visualisation**

| Constant | Default | Description |
|---|---|---|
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
Converts the radar cloud to a 2D depth image in spherical space (azimuth × elevation grid, depth as pixel value). See [Network Architecture](#network-architecture) for full details. Only radar is used in spherical space — the radar sensor frame is the only one where az/el/depth is physically meaningful. Vision is merged back in COLMAP frame at the end.

### `network/models.py`
Four architectures, all sharing the same output interface `(B, 1, H, W)` with `Sigmoid` output (normalised depth in (0, 1)). Input channels adapt automatically: `in_ch=2` (radar-only) or `in_ch=4` (multimodal — set by `--vision_mask_ratio`).

| Name | Description | Params |
|------|-------------|--------|
| `unet_attn` | `unet_small` + self-attention at bottleneck for global depth context. **Recommended. Default.** | ~3.9M |
| `unet_small` | Lightweight U-Net, 3 levels, 32–256 channels. Good balance of quality and speed. | ~1.9M |
| `simple_cnn` | Plain conv encoder-decoder, no skip connections. Fast sanity check. | ~200K |
| `unet_deep` | Deeper U-Net, 4 levels, 64–1024 channels. More capacity, slower. | ~14M |

### `network/train.py`
Three network training modes (self-supervised, supervised hold-out, multimodal) — see [Training Strategies](#training-strategies) for details. At inference, predicts depth for unobserved cells near real radar returns, back-projects to 3D, and merges with the baseline cloud. Writes `loss_history_<model>.json` after training for plotting.

### `network/densify_vision.py`
Dense vision point cloud generation using **Depth Anything v2**. For each of the 33 camera images: runs the depth model, fits an affine scale to SfM anchor points visible in that image (converting from model metres to COLMAP units), back-projects every valid pixel to 3D, and voxel-downsamples. After merging all per-image clouds and applying the same 3D outlier filter as the radar model, produces `vision_dense_xyz.npy`. Optionally combines with radar network predictions to build a dual-model submission. Requires `pip install transformers pillow`.

### `network/plot_loss.py`
Plots training curves (total loss, MSE, smoothness, val_mse) and learning rate on a log-scale interactive Plotly chart. Falls back to matplotlib if plotly is unavailable.

### `network/sweep.py`
Hyperparameter sweep for the supervised radar model. Runs two phases:
1. **Training sweep** — grid over `mask_ratio` × `lambda_smooth`; selects the best configuration by validation MSE on held-out cells.
2. **Inference sweep** — runs inference-only with the best checkpoint across a range of `max_interp_dist` values, reporting generated point count at each radius (the quality/quantity tradeoff).

Results saved to `processed/sweep_results.json`. Checkpoints from each run are preserved as `processed/checkpoints/sweep_mr{mask_ratio}_ls{lambda_smooth}.pt`.

```bash
python network/sweep.py --processed_dir processed --data_dir data
```

### `network/plot_spherical.py`
Visualises the radar cloud in 2D spherical (azimuth × elevation) space, coloured by range. With `--generated_xyz`, adds a second panel showing the network-predicted new points back-projected into sensor frame alongside the 430-point baseline, so you can see where the U-Net is filling in. Falls back to matplotlib if plotly is unavailable.

```bash
# Baseline only
python network/plot_spherical.py --processed_dir processed --data_dir data

# Baseline + predictions (two-panel)
python network/plot_spherical.py \
    --processed_dir processed \
    --data_dir data \
    --generated_xyz processed/generated_xyz.npy

# Save to file
python network/plot_spherical.py \
    --processed_dir processed \
    --data_dir data \
    --generated_xyz processed/generated_xyz.npy \
    --out spherical.png
```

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

**Self-supervised (original, all observed cells as target):**
```bash
python network/train.py \
    --processed_dir processed \
    --data_dir data \
    --out_dir processed \
    --model unet_small \
    --epochs 500
```

**Supervised hold-out masking (recommended — sweep-tuned defaults, see [Training Strategies](#training-strategies)):**
```bash
python network/train.py \
    --processed_dir processed \
    --data_dir data \
    --out_dir processed \
    --model unet_attn \
    --epochs 500
# mask_ratio=0.3, lambda_smooth=0.001, max_interp_dist=5.0 are now config defaults
```

**Loss function options:**
```bash
# Default: Huber (delta=0.02; sweep result — 65% lower val_mse than MSE)
python network/train.py --processed_dir processed --data_dir data --model unet_attn --epochs 500

# Explicit Huber with custom delta (~1.6 m abs at depth_max≈80 m)
python network/train.py --processed_dir processed --data_dir data --model unet_attn --epochs 500 \
    --loss huber --huber_delta 0.02

# MSE baseline (L2 on held-out cells)
python network/train.py --processed_dir processed --data_dir data --model unet_attn --epochs 500 \
    --loss mse
```

Validation always uses MSE regardless of `--loss`, so val_mse is comparable across runs.

Key options:
```
--model               simple_cnn | unet_small | unet_attn | unet_deep
--loss                huber (default) | mse — training data loss function
--huber_delta         Huber threshold in normalised depth units (default: 0.02 ≈ 1.6 m)
--mask_ratio          0 = self-supervised; 0.3 = hold out 30% as targets (default: 0.3)
--supervise_kept      also compute radar loss on kept (input) cells, not just held-out
--vision_mask_ratio   None = radar-only (default); 0.0 = vision as context; 0.3 = also
                      hold out 30% of in-FOV vision cells as targets (enables multimodal)
--lambda_radar        radar loss weight in multimodal mode (default: 1.0)
--lambda_vision       vision loss weight in multimodal mode (default: 0.5)
--epochs              training epochs (default: 500)
--patience            early stopping: halt after N epochs without improvement; 0 = disabled (default: 50)
--lr                  learning rate (default: 1e-3)
--lambda_smooth       smoothness regularisation weight (default: 0.001)
--max_interp_dist     max angular distance (°) from real return to accept predictions (default: 5.0)
--outlier_max_dist    drop inferred points > N COLMAP units from reference; 0 = disabled (default: 3.0)
--az_step             azimuth grid resolution in degrees (default: 1.0)
--el_step             elevation grid resolution in degrees (default: 1.0)
--save_every          save checkpoint every N epochs (default: 100)
```

Outputs saved to `processed/`:
- `checkpoints/unet_attn_best.pt` — best weights during training
- `loss_history_unet_attn.json` — per-epoch loss for `plot_loss.py`
- `generated_xyz.npy` — new points predicted by network
- `generated_full_xyz.npy` — original merged cloud + new points
- `submission/sparse/0/` — COLMAP model ready for evaluation

**Plot loss curves:**
```bash
python network/plot_loss.py processed/loss_history_unet_attn.json
# or save to file:
python network/plot_loss.py processed/loss_history_unet_attn.json --out loss.png
```

### Step 4b — Dense vision densification (optional, dual-model)

Runs Depth Anything v2 on all 33 camera images to generate a dense point cloud, scale-aligned to COLMAP using the SfM points as anchors. Downloads the model (~97 MB) on first run.

```bash
# Extract camera images (one-time — camera JPEGs come from All_images.zip)
unzip data/All_images.zip -d data/

# Install vision dependencies (one-time)
pip install transformers pillow torchvision

# Vision densification only (adds dense vision cloud to baseline)
python network/densify_vision.py \
    --processed_dir processed \
    --data_dir data \
    --images_dir data/All_images

# Dual-model: combine with radar network predictions (run Step 4 first)
python network/densify_vision.py \
    --processed_dir processed \
    --data_dir data \
    --images_dir data/All_images \
    --radar_xyz processed/generated_xyz.npy
```

Outputs saved to `processed/`:
- `vision_dense_xyz.npy` — new dense vision points (after outlier filter)
- `dual_model_xyz.npy` — baseline + radar new + vision dense
- `dual_submission/sparse/0/` — COLMAP model for submission

Key options:
```
--voxel_size      voxel cell size for deduplication in COLMAP units (default: 0.10 ≈ 10 cm)
--max_depth       clip depth beyond this many metres (default: 80.0)
--outlier_max_dist  drop points farther than this from reference (default: 3.0)
--model_id        swap to Large model for higher quality (~340 MB)
```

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

## Network Architecture

### Overview

All network architectures in this pipeline are **convolutional encoder-decoders** (U-Net style) that operate on a 2D depth image in radar spherical space. The shared approach:

1. **Project** the 430-point radar cloud to a 2D image in spherical (azimuth × elevation) space — roughly 32×147 pixels at 1°/cell, ~9% occupied. The `unet_attn` model adds a multi-head self-attention block at the U-Net bottleneck, giving the network global context across the full depth image; the other models use local convolutional context only.

2. **Train** to complete the sparse depth image. Loss = MSE on the supervised cells + total variation smoothness regularisation weighted by `--lambda_smooth`. Training uses **early stopping**: halts after `--patience` epochs without improvement in the tracked metric (validation MSE in supervised mode; total loss in self-supervised mode).

3. **Filter at inference**: predicted depth values are accepted only within `MAX_INTERP_DIST°` of a real radar return (the proximity filter), clipped to the observed depth range, and must exceed `PRED_DEPTH_MIN`. This prevents the network from filling the entire az/el bounding box with a smooth surface.

4. **Back-project and merge**: accepted predictions are converted from spherical to 3D sensor space, transformed to COLMAP world frame, and combined with the baseline vision+radar cloud:

```
baseline merged cloud  (16,906 vision + 430 radar points)
  + network-predicted new points
  [+ dense vision points, dual-model only]
  = final output → points3D.bin
```

The submission file contains all points without any sensor-type label — the Chamfer Distance metric only uses xyz coordinates, so radar and vision points are indistinguishable in the output.

### Why spherical space?

The 430 radar points from a single frame are extremely sparse in 3D space — but they have natural structure in **spherical coordinates** (azimuth, elevation, depth). Points at similar azimuth/elevation angles and similar depth almost certainly belong to the same physical surface. This makes the radar data look like a sparse depth image when projected onto an az/el grid, and CNNs are exactly designed to exploit such local 2D structure.

**Vision in spherical space (optional).** The vision cloud covers a ~360° scene while the radar has a ~120° forward-facing FOV. In radar-only mode, vision points scatter incoherently across a ~360° grid, so they are excluded. But the ~⅓ of vision points that *do* fall inside the radar's FOV can be projected onto the *same* az/el grid as radar, giving the network richer context for interpolation. Vision outside the radar FOV is always merged back in COLMAP frame at the output stage.

### Grid representation

**Radar-only mode** (default):
```
radar sensor Cartesian (430 pts)
        ↓  cartesian_to_spherical()
azimuth × elevation grid at 1° resolution  (config: AZ_STEP, EL_STEP)
  → approximately 32 rows × 147 cols ≈ 4700 cells
  → ~430 occupied cells out of ~4700 = ~9% occupancy
  → channel 0: normalised radar depth  (depth / depth_max, zero where unobserved)
  → channel 1: radar binary mask       (1 where a real radar return exists)
```

**Multimodal mode** (`--vision_mask_ratio`):
```
radar (430 pts) + vision in-FOV subset (~5 000 pts estimated)
        ↓  cartesian_to_spherical() for both
same azimuth × elevation grid
  → channel 0: normalised radar depth
  → channel 1: radar mask
  → channel 2: normalised vision depth  (same depth_max as radar; clipped to [0, 1])
  → channel 3: vision mask
```

Both modalities are normalised by the radar's `depth_max`, so depth values are directly comparable in the shared [0, 1] scale. At inference, predictions are only accepted within `MAX_INTERP_DIST` degrees (default `3.0°`) of a real **radar** return — we generate new points near radar evidence, not near vision (which is already in the merged cloud). Predictions are also clipped to `[depth_min, depth_max]` and must exceed `PRED_DEPTH_MIN`.

### Full pipeline

```
radar cloud (430 pts, sensor Cartesian)          vision cloud (16,906 pts, COLMAP)
        ↓  cartesian_to_spherical()                      ↓  colmap_to_radar_sensor()
                                                          ↓  cartesian_to_spherical()
                                                          ↓  filter to radar az/el FOV
                                                          (multimodal only)
        ↓──────────────── az/el grid (H × W) ────────────↓
2D input:  ch 0  radar depth norm                ch 2  vision depth norm  ← multimodal
           ch 1  radar mask                      ch 3  vision mask        ← multimodal
        ↓  network  (B, 2 or 4, H, W) → (B, 1, H, W)
predicted unified depth image  —  Sigmoid output in (0, 1)
        ↓  decode_prediction():
           • keep only unobserved cells (radar mask == 0)
           • keep only cells within MAX_INTERP_DIST° of a real radar return
           • keep only cells with pred > PRED_DEPTH_MIN
           • denormalise: depth = pred * depth_max
        ↓  spherical_to_cartesian()   →   sensor Cartesian
        ↓  radar_to_colmap()          →   COLMAP world frame
        ↓  np.vstack([merged_xyz, xyz_new])
final output cloud  (full vision cloud + radar + network-predicted new points)
```

> **Note:** the proximity filter always uses radar returns, not vision. We only generate *new* points near radar evidence — vision is already fully represented in `merged_xyz` and adding predictions near it would create near-duplicate points.

### Architectures

All four models share the output interface `(B, 1, H, W)` with `Sigmoid` output. Input channels are set automatically (`in_ch=2` radar-only, `in_ch=4` multimodal). Swap architecture with `--model`.

| Name | Params (2-ch / 4-ch) | Description |
|------|---------------------|-------------|
| `unet_attn` | ~3.9M / ~3.9M | `unet_small` + multi-head self-attention at the bottleneck (~72 positions after 3 downsamples). Global context lets a radar return at one azimuth inform predictions elsewhere, and lets radar and vision cells mutually inform each other in multimodal mode. **Recommended. Default.** |
| `unet_small` | ~1.9M / ~1.9M | 3-level U-Net, 32–256 channels, skip connections. Lighter option; good for quick iteration. |
| `simple_cnn` | ~200K / ~200K | Plain encoder-decoder, no skip connections. Fast to train; use for a sanity check. |
| `unet_deep` | ~14M / ~14M | 4-level U-Net, 64–1024 channels. More capacity; may help with complex scenes but risks overfitting on a single radar frame. |

> The parameter count is nearly the same regardless of input channels because the first convolutional layer is tiny relative to the rest of the network.

### Training strategies

Three network training modes (plus a separate vision densification pipeline — see [Dual model](#dual-model-radar-supervised--depth-anything-vision-densification)). Loss, smoothness regularisation, augmentation, and early stopping work the same across all network modes.

---

#### Self-supervised (default, `--mask_ratio 0`)

The network is trained to reproduce the observed radar depth values from a **Gaussian-noise-corrupted copy** of the same input (denoising autoencoder style). The loss is computed only on the observed cells.

```
input : observed depth + noise (std AUG_NOISE_STD=0.005)  →  network  →  full depth image
loss  : masked_MSE(pred, clean_depth, observed_mask)
      + λ * total_variation(pred)
```

The self-supervised signal is weak — the network is penalised only on cells it already has data for. Generalisation to unobserved cells happens implicitly through the smoothness loss and skip connections.

**Use when:** you want a quick baseline or don't want to tune masking hyperparameters.

---

#### Supervised hold-out masking (`--mask_ratio 0.3`, recommended)

At each training step, a random fraction of observed cells (controlled by `--mask_ratio`, recommended value `0.3`) are hidden from the network. The network sees only the remaining cells and must predict the held-out ones. The loss is computed *only on the held-out cells*, so the network is directly penalised for failing to interpolate depths it cannot see.

```
observed cells  ──random split──►  kept (1−mask_ratio)  →  input to network
                                   held-out (mask_ratio) →  loss target only

input : kept_depth + noise (std AUG_NOISE_STD)  →  network  →  full depth image
loss  : masked_MSE(pred, clean_depth, held_out_mask)
      + λ * total_variation(pred)
```

Because the split is re-randomised every epoch, the network sees all observed cells as both context and target across training — it cannot simply memorise positions.

**Why random (not spatial blocks)?** The actual inference task is *local interpolation* — predicting cells within `MAX_INTERP_DIST`° of real returns. Random masking preserves neighbours of each held-out cell, giving the network the local context it needs to learn this interpolation. Masking spatial blocks would instead teach extrapolation.

Add `--supervise_kept` to also compute loss on the kept (input) cells — this increases gradient signal per step at the cost of a slightly noisier training objective.

**Use when:** you want the best generalisation to unobserved cells. **This is the primary recommended approach**, paired with `--model unet_attn`. Sweep results: `mask_ratio=0.3` (best val_mse=0.00106), `lambda_smooth=0.001` (10× lower than previous default — heavy smoothing prevents fitting sharp depth edges), `MAX_INTERP_DIST=5.0` (adds ~480 pts vs 3.0° at minimal quality cost). All three are now `config.py` defaults.

---

#### Multimodal: vision context + supervised (`--vision_mask_ratio`)

Enables a 4-channel input by projecting the vision cloud's in-FOV subset onto the radar's az/el grid. This lets the network see a much denser depth signal — vision has ~5 000× more in-FOV points than radar — so gaps between radar returns can be filled using surface geometry already measured by the cameras.

**What gets projected**: only vision points inside the radar's azimuth/elevation bounding box (~120° forward FOV). Vision points outside that box cannot be placed on the grid; they are still merged into the final output in COLMAP frame as usual.

**Training objective**: the network outputs a single depth channel supervised by both modalities through weighted losses:

```
L = LAMBDA_RADAR  * masked_MSE(pred, radar_depth,  radar_held_out_mask)
  + LAMBDA_VISION * masked_MSE(pred, vision_depth, vision_held_out_mask)
  + λ * total_variation(pred)
```

Both depth images are normalised by the same `depth_max` (radar's observed max), so the targets are on the same scale and the single output channel predicts "depth at this az/el cell regardless of which sensor observed it."

**Attention across modalities**: in `unet_attn`, the self-attention at the bottleneck lets every spatial position attend to every other, so a vision cell at (az=30°, el=5°) with depth=12 m directly informs a nearby radar gap and vice versa — without any explicit cross-modal matching logic.

**Three sub-modes**:

| `--vision_mask_ratio` | What changes |
|---|---|
| *(not set)* | Radar-only; vision merged in COLMAP frame only (default) |
| `0.0` | Vision projected as extra context channels; no vision prediction loss |
| `0.3` | Vision projected + 30% of in-FOV vision cells held out and supervised |

```bash
# Multimodal: vision as context only (radar supervised as before)
python network/train.py \
    --processed_dir processed \
    --data_dir data \
    --model unet_attn \
    --mask_ratio 0.5 \
    --vision_mask_ratio 0.0 \
    --epochs 500

# Multimodal: both modalities supervised
python network/train.py \
    --processed_dir processed \
    --data_dir data \
    --model unet_attn \
    --mask_ratio 0.5 \
    --vision_mask_ratio 0.3 \
    --epochs 500

# Tune per-modality loss weights (defaults: lambda_radar=1.0, lambda_vision=0.5)
python network/train.py \
    --processed_dir processed \
    --data_dir data \
    --model unet_attn \
    --mask_ratio 0.5 \
    --vision_mask_ratio 0.3 \
    --lambda_radar 1.0 \
    --lambda_vision 0.5 \
    --epochs 500
```

**Use when:** you want the network to exploit the denser vision geometry to better interpolate between sparse radar returns. Pair with `--model unet_attn` so the attention layer can integrate information across both modalities.

---

#### Dual model: radar supervised + Depth Anything vision densification

An also-recommended submission strategy for maximum point coverage. Two independent models run separately and their outputs are merged — no joint training required.

**Radar model (`network/train.py`):**  
`unet_attn` with supervised hold-out masking in radar spherical space. Produces a few hundred new points near existing radar returns. See [Supervised hold-out masking](#supervised-hold-out-masking) above.

**Vision model (`network/densify_vision.py`):**  
For each of the 33 camera images, [Depth Anything v2 Metric-Outdoor](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf) predicts a dense per-pixel depth map. The model's approximate metres are converted to COLMAP units by fitting an affine scale (`d_colmap ≈ s × d_pred + bias`) to SfM 3D points visible in that image. The back-projected points are voxel-downsampled (default 10 cm) and filtered with the same 3D outlier filter as the radar model. After merging all 33 images and a final global voxel pass, this produces `vision_dense_xyz.npy`.

**Why two separate models?**  
The radar model works in radar spherical space (az/el/depth) where SfM vision points are geometrically incoherent. The vision model works in image space where radar returns are too sparse to be useful. The two estimation tasks have no overlap, so their outputs combine additively without interference.

**Final combination:**
```
merged_xyz  (baseline: 16,906 vision + 430 radar)
  + generated_xyz     (radar model new points)
  + vision_dense_xyz  (Depth Anything new points)
  = dual_model_xyz.npy  →  dual_submission/sparse/0/
```

**Use when:** you want the highest total point coverage. The 33 camera JPEGs (`00740.jpg`–`00772.jpg`) must be extracted first: `unzip data/All_images.zip -d data/`. The depth model downloads automatically (~97 MB) on first run. Requires `pip install transformers pillow torchvision`.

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