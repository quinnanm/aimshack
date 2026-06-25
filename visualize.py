"""
visualize.py
============
General-purpose 3D point cloud visualizer using plotly.
Accepts any number of named point clouds — baseline, radar, generated points, etc.

Usage (CLI):
    # Show baseline merged cloud
    python visualize.py --processed_dir ./processed

    # Show baseline + a generated cloud from a network
    python visualize.py --processed_dir ./processed \
                        --extra generated_xyz.npy:Generated:blue

    # Show only specific clouds
    python visualize.py --processed_dir ./processed \
                        --clouds vision radar

Usage (API):
    from visualize import plot_clouds, load_processed

    clouds = load_processed("./processed")
    plot_clouds(clouds, title="My clouds")

    # Add network output
    import numpy as np
    generated = np.load("generated_xyz.npy")
    clouds["generated"] = dict(
        xyz   = generated,
        color = "blue",
        size  = 2,
        name  = "Network output",
    )
    plot_clouds(clouds)
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import VIZ_MAX_PTS


# =============================================================================
# API
# =============================================================================

def load_processed(processed_dir: str) -> dict:
    """
    Load precomputed arrays from preprocess.py output directory.
    Returns a dict of named point clouds ready for plot_clouds().

    Keys: 'vision', 'radar', 'merged'
    Each value: dict(xyz, color, size, name)
    """
    d = Path(processed_dir)

    def _load(name):
        p = d / f"{name}.npy"
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Run preprocess.py --out_dir {processed_dir} first."
            )
        return np.load(p)

    vision_xyz = _load("vision_xyz")
    vision_rgb = _load("vision_rgb")
    radar_xyz  = _load("radar_xyz")
    merged_xyz = _load("merged_xyz")
    merged_rgb = _load("merged_rgb")

    # Build plotly color strings for clouds that have RGB
    def _rgb_colors(rgb):
        return [f"rgb({r},{g},{b})" for r, g, b in rgb]

    return {
        "vision": dict(
            xyz   = vision_xyz,
            color = _rgb_colors(vision_rgb),
            size  = 1.5,
            name  = f"vision sparse ({len(vision_xyz):,} pts)",
        ),
        "radar": dict(
            xyz   = radar_xyz,
            color = "red",
            size  = 4,
            name  = f"radar aligned ({len(radar_xyz):,} pts)",
        ),
        "merged": dict(
            xyz   = merged_xyz,
            color = _rgb_colors(merged_rgb),
            size  = 1.5,
            name  = f"merged ({len(merged_xyz):,} pts)",
        ),
    }


def plot_clouds(clouds: dict, title: str = "Point Cloud Visualization",
                max_pts: int = VIZ_MAX_PTS):
    """
    Plot any number of named point clouds in a single interactive 3D figure.

    Parameters
    ----------
    clouds : dict
        Keys are cloud names (used in legend). Values are dicts with:
            xyz    : np.ndarray (N, 3) — required
            color  : str | list[str] | np.ndarray — fixed color, list of
                     'rgb(r,g,b)' strings, or scalar array for colorscale
            size   : int (default 2)
            name   : str — legend label (overrides key if provided)
            colorscale : str (default 'Viridis') — used when color is scalar array
            showscale  : bool (default False) — show colorbar
    title : str
        Plot title.
    max_pts : int
        Subsample clouds larger than this for rendering performance.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("plotly is required for visualization. pip install plotly")

    fig = go.Figure()

    for key, cloud in clouds.items():
        xyz    = np.asarray(cloud["xyz"])
        color  = cloud.get("color", "lightgray")
        size   = cloud.get("size", 2)
        label  = cloud.get("name", f"{key} ({len(xyz):,} pts)")
        cscale = cloud.get("colorscale", "Viridis")
        show_s = cloud.get("showscale", False)

        # Subsample if too large
        if len(xyz) > max_pts:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(xyz), max_pts, replace=False)
            xyz = xyz[idx]
            if isinstance(color, (list, np.ndarray)) and len(color) == len(cloud["xyz"]):
                color = (np.array(color)[idx]
                         if isinstance(color, np.ndarray)
                         else [color[i] for i in idx])
            print(f"  [{key}] subsampled to {max_pts:,} pts for display")

        fig.add_trace(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
            mode="markers",
            marker=dict(
                size       = size,
                color      = color,
                colorscale = cscale,
                showscale  = show_s,
            ),
            name=label,
        ))

    fig.update_layout(
        scene_aspectmode = "data",
        legend           = dict(itemsizing="constant"),
        title            = title,
    )
    fig.show()


def chamfer_distance(A: np.ndarray, B: np.ndarray) -> float:
    """
    Compute symmetric Chamfer Distance between two point clouds.
    CD(A,B) = mean_a(min_b ||a-b||^2) + mean_b(min_a ||b-a||^2)
    """
    from scipy.spatial import cKDTree
    d_ab, _ = cKDTree(B).query(A, k=1)
    d_ba, _ = cKDTree(A).query(B, k=1)
    return float(d_ab.mean() + d_ba.mean())


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Visualize point clouds")
    parser.add_argument("--processed_dir", default="./processed",
                        help="Output directory from preprocess.py")
    parser.add_argument("--clouds", nargs="+",
                        choices=["vision", "radar", "merged"],
                        default=["vision", "radar"],
                        help="Which baseline clouds to show (default: vision radar)")
    parser.add_argument("--extra", action="append", default=[],
                        metavar="FILE:NAME:COLOR",
                        help="Extra point clouds to overlay (repeat for multiple). "
                             "Format: path/to/xyz.npy:LegendName:color  "
                             "e.g. --extra generated_xyz.npy:Generated:blue")
    parser.add_argument("--title", default="Point Cloud Visualization")
    parser.add_argument("--max_pts", type=int, default=VIZ_MAX_PTS)
    args = parser.parse_args()

    # Load baseline clouds
    all_clouds = load_processed(args.processed_dir)

    # Filter to requested clouds
    clouds_to_show = {k: all_clouds[k] for k in args.clouds if k in all_clouds}

    # Load any extra clouds
    for spec in args.extra:
        parts = spec.split(":")
        if len(parts) != 3:
            print(f"  Warning: skipping malformed --extra spec '{spec}' "
                  f"(expected FILE:NAME:COLOR)")
            continue
        fpath, name, color = parts
        if not os.path.exists(fpath):
            print(f"  Warning: {fpath} not found, skipping")
            continue
        xyz = np.load(fpath)
        clouds_to_show[name] = dict(
            xyz   = xyz,
            color = color,
            size  = 3,
            name  = f"{name} ({len(xyz):,} pts)",
        )
        print(f"  Loaded extra cloud '{name}': {len(xyz):,} pts from {fpath}")

    print(f"Plotting {len(clouds_to_show)} cloud(s)...")
    plot_clouds(clouds_to_show, title=args.title, max_pts=args.max_pts)


if __name__ == "__main__":
    main()