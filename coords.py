"""
coords.py
=========
All coordinate math for the AIMS hackathon pipeline.

Covers:
  - Cartesian <-> spherical (azimuth-elevation-depth) conversion
  - Radar sensor frame -> COLMAP world frame transform (and inverse)
  - Umeyama scale estimation

This module is pure numpy — no I/O, no file reading.

Coordinate conventions (matching the View of Delft / baseline notebook):
  Azimuth  : degrees, arctan2(-y, x), wrapped to [-180, 180)
  Elevation: degrees, arctan2(z, sqrt(x^2 + y^2))
  Depth    : metres, Euclidean range sqrt(x^2 + y^2 + z^2)

Radar->camera axis rotation (View of Delft):
  cam_x = -rad_y
  cam_y = -rad_z
  cam_z =  rad_x

Typical network training usage:
    from coords import (cartesian_to_spherical, spherical_to_cartesian,
                        radar_to_colmap)

    # Convert radar (sensor frame) to spherical for network input
    # NOTE: only radar is used in spherical space — vision covers a much
    # wider angular range and cannot be meaningfully projected into the
    # radar's narrow FOV. Vision is merged back in COLMAP frame at the end.
    radar_sensor = radar_raw[:, :3]
    sph_input    = cartesian_to_spherical(radar_sensor)  # (M, 3): az, el, depth

    # ... network predicts sph_pred (M, 3) in sensor spherical frame ...

    # Convert predictions: sensor spherical -> sensor Cartesian -> COLMAP frame
    xyz_sensor = spherical_to_cartesian(sph_pred)
    xyz_colmap = radar_to_colmap(xyz_sensor, cam_R, cam_t, scale)

    # Merge with vision cloud in COLMAP frame
    xyz_full = np.vstack([vision_xyz, xyz_colmap])
"""

import numpy as np


# =============================================================================
# Cartesian <-> Spherical
# =============================================================================

def cartesian_to_spherical(xyz: np.ndarray) -> np.ndarray:
    """
    Convert Cartesian XYZ points to spherical (azimuth, elevation, range).

    Parameters
    ----------
    xyz : (N, 3) float — x, y, z in any consistent Cartesian frame

    Returns
    -------
    sph : (N, 3) float
        col 0 — azimuth   [degrees], wrapped to [-180, 180)
        col 1 — elevation [degrees]
        col 2 — range     [same units as xyz]
    """
    xyz    = np.asarray(xyz, dtype=np.float64)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    range_ = np.sqrt(x**2 + y**2 + z**2)
    az_rad = np.arctan2(-y, x)
    el_rad = np.arctan2(z, np.sqrt(x**2 + y**2))

    az_deg = np.degrees(az_rad)
    el_deg = np.degrees(el_rad)

    # Wrap azimuth to [-180, 180)
    az_deg = np.mod(az_deg + 180, 360) - 180

    return np.column_stack([az_deg, el_deg, range_])


def spherical_to_cartesian(sph: np.ndarray) -> np.ndarray:
    """
    Convert spherical (azimuth, elevation, range) back to Cartesian XYZ.
    Inverse of cartesian_to_spherical().

    Parameters
    ----------
    sph : (N, 3) float
        col 0 — azimuth   [degrees]
        col 1 — elevation [degrees]
        col 2 — range     [metres or COLMAP units]

    Returns
    -------
    xyz : (N, 3) float64 — x, y, z
    """
    sph    = np.asarray(sph, dtype=np.float64)
    az_rad = np.radians(sph[:, 0])
    el_rad = np.radians(sph[:, 1])
    range_ = sph[:, 2]

    x =  range_ * np.cos(el_rad) * np.cos(az_rad)
    y = -range_ * np.cos(el_rad) * np.sin(az_rad)
    z =  range_ * np.sin(el_rad)

    return np.column_stack([x, y, z])


# =============================================================================
# Radar sensor frame <-> COLMAP world frame
# =============================================================================

# radar->camera axis rotation (View of Delft dataset)
_R_RC = np.array([[0, -1,  0],
                  [0,  0, -1],
                  [1,  0,  0]], dtype=np.float64)

# Embedded odometry camera centers for frames 00740-00772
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


def radar_to_colmap(radar_xyz: np.ndarray,
                    cam_R: np.ndarray,
                    cam_t: np.ndarray,
                    scale: float) -> np.ndarray:
    """
    Transform radar points from sensor Cartesian frame to COLMAP world frame.

    Steps:
        1. Rotate from radar axes to camera axes  (R_RC)
        2. Scale from metric to COLMAP units      (scale)
        3. Apply camera pose (R, t) to go to COLMAP world frame

    Parameters
    ----------
    radar_xyz : (M, 3) float — radar points in sensor Cartesian (metres)
    cam_R     : (3, 3) float — COLMAP rotation matrix for the radar frame
    cam_t     : (3,)   float — COLMAP translation vector for the radar frame
    scale     : float  — metric->COLMAP scale (from umeyama_scale)

    Returns
    -------
    xyz_colmap : (M, 3) float64 — radar points in COLMAP world frame
    """
    radar_xyz  = np.asarray(radar_xyz, dtype=np.float64)
    p_cam      = (_R_RC @ radar_xyz.T).T
    xyz_colmap = (cam_R.T @ ((scale * p_cam).T - cam_t[:, None])).T
    return xyz_colmap


def colmap_to_radar_sensor(xyz_colmap: np.ndarray,
                            cam_R: np.ndarray,
                            cam_t: np.ndarray,
                            scale: float) -> np.ndarray:
    """
    Invert the radar->COLMAP transform to bring COLMAP-frame points
    back into the radar sensor Cartesian frame (metres).

    Inverse of radar_to_colmap(). Use this to bring the vision cloud
    into the radar sensor frame before converting both to spherical,
    so both modalities share a common physically meaningful coordinate space.

    Parameters
    ----------
    xyz_colmap : (N, 3) float — points in COLMAP world frame
    cam_R      : (3, 3) float — COLMAP rotation matrix for the radar frame
    cam_t      : (3,)   float — COLMAP translation vector for the radar frame
    scale      : float  — metric->COLMAP scale

    Returns
    -------
    xyz_sensor : (N, 3) float64 — points in radar sensor Cartesian frame (metres)
    """
    xyz_colmap = np.asarray(xyz_colmap, dtype=np.float64)
    # Invert COLMAP world -> camera frame
    p_cam = (cam_R @ xyz_colmap.T + cam_t[:, None]).T / scale
    # Invert radar->camera rotation (R_RC orthogonal so inv = transpose)
    return (_R_RC.T @ p_cam.T).T


# =============================================================================
# Scale estimation
# =============================================================================

def umeyama_scale(src: np.ndarray, dst: np.ndarray) -> float:
    """
    Estimate scale factor s such that dst ≈ s * R * src + t.

    Parameters
    ----------
    src : (N, 3) — source points (e.g. odometry camera centers in metres)
    dst : (N, 3) — target points (e.g. COLMAP camera centers)

    Returns
    -------
    scale : float
    """
    src, dst = np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
    sm, dm   = src.mean(0), dst.mean(0)
    sc, dc   = src - sm, dst - dm
    U, D, Vt = np.linalg.svd((dc.T @ sc) / len(src))
    S        = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    return float(np.trace(np.diag(D) @ S) / ((sc**2).sum() / len(src)))


def compute_scale_from_poses(imgs_by_num: dict) -> float:
    """
    Compute the metric->COLMAP scale factor by matching embedded odometry
    camera centers against the COLMAP-registered camera centers.

    Parameters
    ----------
    imgs_by_num : dict[frame_stem -> {R, t, C}]

    Returns
    -------
    scale : float
    """
    common = sorted(set(imgs_by_num) & set(ODOM_CENTERS))
    if len(common) < 3:
        raise RuntimeError(
            f"Only {len(common)} frames overlap with embedded odometry — need >= 3"
        )
    return umeyama_scale(
        np.array([ODOM_CENTERS[k] for k in common]),
        np.array([imgs_by_num[k]["C"] for k in common]),
    )


# =============================================================================
# Self-test
# =============================================================================

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # Test 1: Cartesian -> spherical -> Cartesian round-trip
    # Avoid points near origin where atan2 is unstable
    pts  = rng.uniform(1, 10, (100, 3)) * rng.choice([-1, 1], (100, 3))
    sph  = cartesian_to_spherical(pts)
    pts2 = spherical_to_cartesian(sph)
    err  = np.abs(pts - pts2).max()
    print(f"Spherical round-trip max error : {err:.2e}  "
          f"({'PASS' if err < 1e-10 else 'FAIL'})")

    # Test 2: radar_to_colmap -> colmap_to_radar_sensor round-trip
    cam_R = np.eye(3)
    cam_t = np.array([1.0, 2.0, 3.0])
    scale = 1.03
    radar = rng.uniform(-5, 5, (50, 3))
    colmap_pts   = radar_to_colmap(radar, cam_R, cam_t, scale)
    radar_back   = colmap_to_radar_sensor(colmap_pts, cam_R, cam_t, scale)
    err2 = np.abs(radar - radar_back).max()
    print(f"Radar<->COLMAP round-trip error: {err2:.2e}  "
          f"({'PASS' if err2 < 1e-10 else 'FAIL'})")