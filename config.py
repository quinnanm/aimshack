"""
config.py
=========
Central configuration for the AIMS 2026 hackathon pipeline.
All tunable constants live here — change once, propagates everywhere.
"""

# ── Dataset / sensor ──────────────────────────────────────────────────────────

RADAR_FRAME           = "00750"   # frame number of the radar binary file
RCS_CLUTTER_THRESHOLD = -35.0     # dBsm; returns below this are likely clutter
                                  # (not yet wired into the pipeline — see dataset.py)

# ── Spherical grid ────────────────────────────────────────────────────────────

AZ_STEP         = 1.0   # azimuth grid resolution (degrees)
EL_STEP         = 1.0   # elevation grid resolution (degrees)
MAX_INTERP_DIST = 5.0   # max angular distance (degrees) from a real radar return
                        # within which network predictions are accepted at inference
                        # (sweep result: 3.0→5.0 adds ~480 pts at minimal quality cost)

# ── Training ──────────────────────────────────────────────────────────────────

DEFAULT_MODEL          = "unet_attn"
DEFAULT_LOSS           = "huber"  # training loss: "mse" or "huber"
                                  # (sweep result: Huber beats MSE by 65% on val_mse)
HUBER_DELTA            = 0.02     # Huber threshold in normalised depth units
                                  # (~1.6 m absolute at depth_max ≈ 80 m); cells with
                                  # |pred − target| > delta switch from L2 to L1
                                  # (sweep result: delta=0.02 best across [0.02,0.05,0.1,0.2,0.5])
DEFAULT_EPOCHS         = 500
DEFAULT_LR             = 1e-3
DEFAULT_LAMBDA_SMOOTH  = 0.001  # total-variation smoothness loss weight
                                # (sweep result: 0.01→0.001; heavy smoothing hurts
                                #  fitting of sharp depth edges between objects)
DEFAULT_PRINT_EVERY    = 50     # print loss every N epochs
DEFAULT_SAVE_EVERY     = 100    # save periodic checkpoint every N epochs
EARLY_STOP_PATIENCE    = 50     # stop when the tracked metric (val_mse supervised; total
                                 # loss self-supervised) fails to improve for this many
                                 # epochs; 0 = disabled
AUG_NOISE_STD          = 0.005  # std of Gaussian noise added to depth input during training
DEFAULT_MASK_RATIO     = 0.3    # fraction of observed cells held out as supervised targets
                                # (sweep result: 0.3 is best; 0 = self-supervised)
DEFAULT_SUPERVISE_KEPT = False   # if True, also compute loss on kept (input) cells
ATTN_NUM_HEADS         = 8      # multi-head attention heads in unet_attn bottleneck
PRED_DEPTH_MIN         = 0.01   # minimum normalised depth accepted from network output
                                # (rejects near-zero predictions before back-projection)

# ── Multimodal training (vision + radar sharing the same spherical grid) ───────
# Only vision points that fall within the radar's ~120° forward FOV can be
# projected into the radar az/el grid; points outside the FOV are still merged
# in COLMAP frame at the output stage as before.
LAMBDA_RADAR  = 1.0   # loss weight for radar held-out cells
LAMBDA_VISION = 0.5   # loss weight for in-FOV vision held-out cells (lower: vision
                      # is already denser, radar completion is the primary objective)
OUTLIER_3D_MAX_DIST = 3.0  # COLMAP units (~metres); new predicted points farther than
                            # this from the nearest reference point are discarded at
                            # inference. Set to 0 to disable. Tune with visualize.py.

# ── Vision densification (Depth Anything v2) ─────────────────────────────────
# Requires: pip install transformers pillow
# Run with: python network/densify_vision.py --images_dir <path/to/jpegs>

DEPTH_MODEL_ID    = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
                    # Metric-Outdoor model predicts absolute depth in metres for
                    # driving-domain scenes; ~97 MB download on first run.
                    # Swap to "...-Large-hf" for higher quality at ~1.3 GB.
DEPTH_VOXEL_SIZE  = 0.10   # COLMAP units — voxel cell side length for per-image and
                             # global deduplication (≈ 10 cm at scale ≈ 1.03)
DEPTH_MAX_RANGE   = 80.0   # metres — depth model predictions beyond this are clipped
                             # (handles sky, far background, model hallucinations)
DEPTH_BORDER_PX   = 10     # pixels — ignore depth within this margin of image edges
                             # (border pixels have systematic depth errors in most models)
DEPTH_MIN_ANCHORS = 5      # minimum SfM anchor points visible in an image to fit the
                             # scale; images with fewer anchors are skipped

# ── Visualisation ─────────────────────────────────────────────────────────────

VIZ_MAX_PTS = 200_000   # subsample clouds larger than this for Plotly rendering
