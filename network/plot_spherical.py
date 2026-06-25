"""
network/plot_spherical.py
=========================
Visualise radar returns in 2D spherical (azimuth × elevation) space.

Shows the 430-point radar baseline as a scatter plot in az/el space,
coloured by range. When --generated_xyz is supplied, a second panel
overlays the network-predicted new points back-projected from COLMAP
world frame into radar sensor frame, so you can see what the U-Net
added relative to the original returns.

Usage:
    # Baseline only
    python network/plot_spherical.py --processed_dir processed --data_dir data

    # Baseline + network predictions (two-panel)
    python network/plot_spherical.py \\
        --processed_dir processed \\
        --data_dir data \\
        --generated_xyz processed/generated_xyz.npy

    # Save to file
    python network/plot_spherical.py \\
        --processed_dir processed \\
        --data_dir data \\
        --generated_xyz processed/generated_xyz.npy \\
        --out spherical.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coords import cartesian_to_spherical, colmap_to_radar_sensor
from preprocess import read_images_bin, _frame_stem
from config import RADAR_FRAME


# =============================================================================
# Helpers
# =============================================================================

def _get_pose(data_dir: str, frame: str):
    """Return (cam_R, cam_t) for the given frame from images.bin."""
    imgs = read_images_bin(str(Path(data_dir) / "images.bin"))
    imgs_by_num = {_frame_stem(k): v for k, v in imgs.items()}
    if frame not in imgs_by_num:
        raise KeyError(
            f"Frame {frame!r} not found in images.bin "
            f"(available: {sorted(imgs_by_num)[:6]}...)"
        )
    im = imgs_by_num[frame]
    return im["R"], im["t"]


# =============================================================================
# Plot
# =============================================================================

def plot_spherical(radar_sph, gen_sph=None, out=None):
    """
    Scatter plot of radar returns in az/el space, coloured by range.

    Parameters
    ----------
    radar_sph : (N, 3) — baseline radar in spherical coords (az°, el°, range)
    gen_sph   : (M, 3) or None — predicted new points in same coords
    out       : str or None — save path; if None, opens browser/window
    """
    az,  el,  rng  = radar_sph[:, 0], radar_sph[:, 1], radar_sph[:, 2]
    rng_min, rng_max = float(rng.min()), float(rng.max())

    has_pred = gen_sph is not None and len(gen_sph) > 0
    if has_pred:
        g_az, g_el, g_rng = gen_sph[:, 0], gen_sph[:, 1], gen_sph[:, 2]

    n_rows = 2 if has_pred else 1

    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        titles = ["Baseline radar (430 pts)"]
        if has_pred:
            titles.append(f"Baseline (grey) + predicted new pts ({len(gen_sph):,})")

        fig = make_subplots(
            rows=n_rows, cols=1,
            subplot_titles=titles,
            vertical_spacing=0.15,
            shared_xaxes=True,
        )

        # Panel 1 — baseline
        fig.add_trace(go.Scatter(
            x=az, y=el,
            mode="markers",
            marker=dict(
                size=9,
                color=rng,
                colorscale="Viridis",
                cmin=rng_min, cmax=rng_max,
                colorbar=dict(title="range (m)", thickness=12),
                showscale=True,
                symbol="circle",
            ),
            name="Radar baseline",
            hovertemplate="az=%{x:.1f}° el=%{y:.1f}° range=%{marker.color:.1f} m<extra></extra>",
        ), row=1, col=1)

        if has_pred:
            # Panel 2 — baseline faded + predictions
            fig.add_trace(go.Scatter(
                x=az, y=el,
                mode="markers",
                marker=dict(
                    size=7,
                    color="rgba(120,120,120,0.35)",
                    symbol="circle",
                ),
                name="Baseline (reference)",
                hoverinfo="skip",
            ), row=2, col=1)

            fig.add_trace(go.Scatter(
                x=g_az, y=g_el,
                mode="markers",
                marker=dict(
                    size=7,
                    color=g_rng,
                    colorscale="Plasma",
                    cmin=rng_min, cmax=rng_max,
                    symbol="x",
                    line=dict(width=1.5),
                    showscale=False,
                ),
                name=f"Predicted ({len(gen_sph):,} pts)",
                hovertemplate="az=%{x:.1f}° el=%{y:.1f}° range=%{marker.color:.1f} m<extra></extra>",
            ), row=2, col=1)

        for r in range(1, n_rows + 1):
            fig.update_yaxes(title_text="elevation (°)", row=r, col=1)
        fig.update_xaxes(title_text="azimuth (°)", row=n_rows, col=1)
        fig.update_layout(
            title="Radar spherical projection (azimuth × elevation)",
            height=380 * n_rows,
            plot_bgcolor="rgb(245,245,250)",
            legend=dict(x=1.08, y=0.5),
        )

        if out:
            fig.write_image(out)
            print(f"Saved to {out}")
        else:
            fig.show()

    except ImportError:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(n_rows, 1, figsize=(14, 4 * n_rows), sharex=True)
        if n_rows == 1:
            axes = [axes]

        sc = axes[0].scatter(az, el, c=rng, cmap="viridis",
                             vmin=rng_min, vmax=rng_max, s=40)
        plt.colorbar(sc, ax=axes[0], label="range (m)")
        axes[0].set_ylabel("elevation (°)")
        axes[0].set_title("Baseline radar (430 pts)")
        axes[0].grid(True, alpha=0.3)

        if has_pred:
            axes[1].scatter(az, el, c="grey", s=20, alpha=0.3, label="Baseline")
            sc2 = axes[1].scatter(g_az, g_el, c=g_rng, cmap="plasma",
                                  vmin=rng_min, vmax=rng_max,
                                  s=20, marker="x",
                                  label=f"Predicted ({len(gen_sph):,})")
            plt.colorbar(sc2, ax=axes[1], label="range (m)")
            axes[1].set_ylabel("elevation (°)")
            axes[1].set_title(f"Baseline + predicted ({len(gen_sph):,} new pts)")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

        axes[-1].set_xlabel("azimuth (°)")
        fig.suptitle("Radar spherical projection (azimuth × elevation)")
        plt.tight_layout()

        if out:
            plt.savefig(out, dpi=150)
            print(f"Saved to {out}")
        else:
            plt.show()


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Plot radar cloud in 2D spherical (az × el) space"
    )
    parser.add_argument("--processed_dir", default="processed",
                        help="Directory containing radar_raw.npy and scale.npy")
    parser.add_argument("--data_dir", default="data",
                        help="Directory containing images.bin (camera pose lookup)")
    parser.add_argument("--generated_xyz", default=None,
                        help="Path to generated_xyz.npy (network predictions, COLMAP frame). "
                             "Adds a second panel showing baseline + predictions.")
    parser.add_argument("--radar_frame", default=RADAR_FRAME,
                        help=f"Frame number for the radar camera pose (default: {RADAR_FRAME})")
    parser.add_argument("--out", default=None,
                        help="Save to file instead of opening browser (e.g. spherical.png)")
    args = parser.parse_args()

    processed = Path(args.processed_dir)
    radar_raw_path = processed / "radar_raw.npy"
    scale_path     = processed / "scale.npy"

    if not radar_raw_path.exists():
        sys.exit(f"Error: {radar_raw_path} not found — run preprocess.py first.")

    radar_raw = np.load(radar_raw_path)
    radar_sph = cartesian_to_spherical(radar_raw[:, :3].astype(np.float64))
    print(
        f"Radar baseline : {len(radar_raw)} pts  "
        f"az=[{radar_sph[:,0].min():.1f}, {radar_sph[:,0].max():.1f}]°  "
        f"el=[{radar_sph[:,1].min():.1f}, {radar_sph[:,1].max():.1f}]°  "
        f"range=[{radar_sph[:,2].min():.1f}, {radar_sph[:,2].max():.1f}] m"
    )

    gen_sph = None
    if args.generated_xyz:
        gen_path = Path(args.generated_xyz)
        if not gen_path.exists():
            print(f"Warning: {gen_path} not found — showing baseline only.")
        else:
            scale        = float(np.load(scale_path))
            cam_R, cam_t = _get_pose(args.data_dir, args.radar_frame)
            gen_colmap   = np.load(gen_path)
            gen_sensor   = colmap_to_radar_sensor(gen_colmap, cam_R, cam_t, scale)
            gen_sph_all  = cartesian_to_spherical(gen_sensor)
            valid        = gen_sph_all[:, 2] > 0   # discard behind-sensor artifacts
            gen_sph      = gen_sph_all[valid]
            print(
                f"Predicted pts  : {len(gen_sph)} "
                f"(filtered from {len(gen_colmap)} COLMAP-frame pts)"
            )

    plot_spherical(radar_sph, gen_sph, out=args.out)


if __name__ == "__main__":
    main()
