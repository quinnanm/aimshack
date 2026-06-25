"""
evaluate.py
===========
Computes Chamfer Distance between a predicted point cloud and the baseline
merged cloud (or a ground truth cloud if available).

Usage (CLI):
    # Compare network prediction against baseline merged cloud
    python evaluate.py --pred    ../processed/generated_xyz.npy \
                       --ref     ../processed/merged_xyz.npy

    # Compare two arbitrary clouds
    python evaluate.py --pred cloud_a.npy --ref cloud_b.npy

    # Run on multiple predictions at once
    python evaluate.py --pred pred1.npy pred2.npy --ref ../processed/merged_xyz.npy

Usage (API):
    from evaluate import chamfer_distance, evaluate_prediction

    cd = chamfer_distance(pred_xyz, ref_xyz)
    print(f"CD: {cd:.6f}")
"""

import argparse
import numpy as np
from pathlib import Path


# =============================================================================
# Core metric
# =============================================================================

def chamfer_distance(A: np.ndarray, B: np.ndarray) -> float:
    """
    Symmetric Chamfer Distance between two point clouds.

    CD(A, B) = (1/|A|) * sum_a min_b ||a - b||^2
             + (1/|B|) * sum_b min_a ||b - a||^2

    Parameters
    ----------
    A, B : (N, 3) and (M, 3) float — point clouds in any consistent frame

    Returns
    -------
    cd : float — lower is better
    """
    from scipy.spatial import cKDTree
    d_ab, _ = cKDTree(B).query(A, k=1)
    d_ba, _ = cKDTree(A).query(B, k=1)
    return float((d_ab ** 2).mean() + (d_ba ** 2).mean())


def chamfer_components(A: np.ndarray, B: np.ndarray) -> dict:
    """
    Return both halves of CD separately, plus useful diagnostics.

    Returns dict with keys:
        cd_total      — full symmetric CD
        cd_A_to_B     — accuracy  (how close pred A is to reference B)
        cd_B_to_A     — completeness (how much of B is covered by A)
        nn_median_AB  — median nearest-neighbour distance A->B
        nn_p90_AB     — 90th percentile NN distance A->B
        n_A, n_B      — point counts
    """
    from scipy.spatial import cKDTree
    d_ab, _ = cKDTree(B).query(A, k=1)
    d_ba, _ = cKDTree(A).query(B, k=1)
    return {
        "cd_total":    float((d_ab**2).mean() + (d_ba**2).mean()),
        "cd_A_to_B":   float((d_ab**2).mean()),   # precision / accuracy
        "cd_B_to_A":   float((d_ba**2).mean()),   # recall / completeness
        "nn_median_AB": float(np.median(d_ab)),
        "nn_p90_AB":    float(np.percentile(d_ab, 90)),
        "n_A": len(A),
        "n_B": len(B),
    }


# =============================================================================
# Convenience wrapper
# =============================================================================

def evaluate_prediction(pred_xyz: np.ndarray,
                        ref_xyz:  np.ndarray,
                        label:    str = "prediction") -> dict:
    """
    Evaluate a predicted point cloud against a reference and print a summary.

    Parameters
    ----------
    pred_xyz : (N, 3) — predicted points (e.g. network output)
    ref_xyz  : (M, 3) — reference points (e.g. baseline merged cloud)
    label    : str    — name shown in the printed summary

    Returns
    -------
    metrics : dict — from chamfer_components()
    """
    metrics = chamfer_components(pred_xyz, ref_xyz)
    print(f"\n── Evaluation: {label} ──────────────────────────")
    print(f"  Points predicted : {metrics['n_A']:>8,}")
    print(f"  Points reference : {metrics['n_B']:>8,}")
    print(f"  CD total         : {metrics['cd_total']:.6f}")
    print(f"    ├ A→B (accuracy)    : {metrics['cd_A_to_B']:.6f}")
    print(f"    └ B→A (completeness): {metrics['cd_B_to_A']:.6f}")
    print(f"  NN median (A→B)  : {metrics['nn_median_AB']:.4f}")
    print(f"  NN p90    (A→B)  : {metrics['nn_p90_AB']:.4f}")
    return metrics


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate point cloud predictions via Chamfer Distance"
    )
    parser.add_argument("--pred", nargs="+", required=True,
                        help="Predicted cloud(s) as .npy files (N, 3)")
    parser.add_argument("--ref",  required=True,
                        help="Reference cloud as .npy file (M, 3)")
    parser.add_argument("--label", nargs="+", default=None,
                        help="Optional labels for each prediction")
    args = parser.parse_args()

    ref_xyz = np.load(args.ref)
    print(f"Reference cloud: {len(ref_xyz):,} points  ({args.ref})")

    labels = args.label or [Path(p).stem for p in args.pred]

    results = {}
    for pred_path, label in zip(args.pred, labels):
        pred_xyz = np.load(pred_path)
        metrics  = evaluate_prediction(pred_xyz, ref_xyz, label=label)
        results[label] = metrics

    # Summary table if multiple predictions
    if len(results) > 1:
        print("\n── Summary ─────────────────────────────────────")
        print(f"{'Name':<25} {'CD total':>12} {'A→B':>12} {'B→A':>12}")
        print("-" * 63)
        for name, m in results.items():
            print(f"{name:<25} {m['cd_total']:>12.6f} "
                  f"{m['cd_A_to_B']:>12.6f} {m['cd_B_to_A']:>12.6f}")


if __name__ == "__main__":
    main()
