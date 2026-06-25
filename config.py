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
MAX_INTERP_DIST = 3.0   # max angular distance (degrees) from a real radar return
                        # within which network predictions are accepted at inference

# ── Training ──────────────────────────────────────────────────────────────────

DEFAULT_MODEL         = "unet_small"
DEFAULT_EPOCHS        = 500
DEFAULT_LR            = 1e-3
DEFAULT_LAMBDA_SMOOTH = 0.01   # total-variation smoothness loss weight
DEFAULT_PRINT_EVERY   = 50     # print loss every N epochs
DEFAULT_SAVE_EVERY    = 100    # save periodic checkpoint every N epochs
AUG_NOISE_STD         = 0.005  # std of Gaussian noise added to depth input during training

# ── Visualisation ─────────────────────────────────────────────────────────────

VIZ_MAX_PTS = 200_000   # subsample clouds larger than this for Plotly rendering
