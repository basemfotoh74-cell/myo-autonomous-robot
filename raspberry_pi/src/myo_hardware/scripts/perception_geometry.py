"""Pure geometry and perception helpers independent of ROS runtime."""

import math

import cv2
import numpy as np


def quaternion_to_rotation_matrix(x, y, z, w):
    """Return 3x3 rotation matrix for unit quaternion (x, y, z, w)."""
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def yaw_from_quaternion(x, y, z, w):
    """Extract yaw angle (rad) from quaternion (x, y, z, w)."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle(angle):
    """Wrap angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def compute_ground_to_image_homography(
    camera_matrix,
    rot_ground_from_cam,
    trans_ground_from_cam,
    ground_z=0.0,
):
    """
    Compute 3x3 homography mapping ground-plane (X_g, Y_g, 1) to image pixels (u, v, 1).

    Uses Lab 3.0 projection model: u ~ K * (R_cg * [X_g, Y_g, ground_z]^T + t_cg).
    """
    r_cg = rot_ground_from_cam.T
    t_cg = -r_cg @ np.asarray(trans_ground_from_cam, dtype=np.float64).reshape(3)
    col3 = r_cg[:, 2] * float(ground_z) + t_cg
    extrinsic_plane = np.column_stack((r_cg[:, 0], r_cg[:, 1], col3))
    return np.asarray(camera_matrix, dtype=np.float64) @ extrinsic_plane


def build_bev_warp_matrix(
    camera_matrix,
    rot_ground_from_cam,
    trans_ground_from_cam,
    x_min=0.35,
    x_max=1.35,
    y_min=-0.75,
    y_max=0.75,
    resolution=0.005,
    ground_z=0.0,
):
    """
    Build image-to-BEV perspective warp matrix M (for cv2.warpPerspective).

    BEV pixel (col, row) corresponds to metric ground coordinates:
      X_g = x_max - row * resolution
      Y_g = y_max - col * resolution
    """
    h_g2i = compute_ground_to_image_homography(
        camera_matrix, rot_ground_from_cam, trans_ground_from_cam, ground_z=ground_z
    )
    # Map BEV pixel (col, row, 1) -> ground (X_g, Y_g, 1)
    m_bev_to_g = np.array(
        [
            [0.0, -resolution, x_max],
            [-resolution, 0.0, y_max],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    h_bev_to_img = h_g2i @ m_bev_to_g
    bev_width = int(round((y_max - y_min) / resolution))
    bev_height = int(round((x_max - x_min) / resolution))
    return h_bev_to_img, (bev_width, bev_height)


def compute_bev_valid_mask(
    h_bev_to_img,
    bev_size,
    img_size,
    rot_ground_from_cam,
    trans_ground_from_cam,
    x_max=1.35,
    y_max=0.75,
    resolution=0.005,
    ground_z=0.0,
):
    """Return binary uint8 mask of BEV pixels that project in front of camera inside image."""
    bev_w, bev_h = bev_size
    img_w, img_h = img_size
    cols, rows = np.meshgrid(np.arange(bev_w), np.arange(bev_h))
    x_g = x_max - rows * resolution
    y_g = y_max - cols * resolution

    r_cg = rot_ground_from_cam.T
    t_cg = -r_cg @ np.asarray(trans_ground_from_cam, dtype=np.float64).reshape(3)
    z_cam = r_cg[2, 0] * x_g + r_cg[2, 1] * y_g + r_cg[2, 2] * ground_z + t_cg[2]

    ones = np.ones_like(x_g, dtype=np.float64)
    bev_pts = np.stack((cols, rows, ones), axis=-1)
    img_pts = bev_pts @ h_bev_to_img.T
    w = img_pts[..., 2]
    valid = (z_cam > 0.05) & (w > 1e-6)
    u = np.where(valid, img_pts[..., 0] / np.maximum(w, 1e-6), -1.0)
    v = np.where(valid, img_pts[..., 1] / np.maximum(w, 1e-6), -1.0)
    in_bounds = valid & (u >= 2.0) & (u < img_w - 2.0) & (v >= 2.0) & (v < img_h - 2.0)
    mask = (in_bounds.astype(np.uint8)) * 255
    kernel = np.ones((5, 5), dtype=np.uint8)
    return cv2.erode(mask, kernel)


def detect_lane_from_bev(
    bev_bgr,
    valid_mask,
    target_lane='right',
    black_threshold=85,
    x_max=1.35,
    y_max=0.75,
    resolution=0.005,
    lookahead_x=0.75,
    lane_spacing=0.44,
    min_tape_width_m=0.015,
    max_tape_width_m=0.10,
    last_center_y=None,
):
    """
    Detect lane lateral offset (m) and heading angle (rad) in base_link from metric BEV.

    Returns (lateral_error_m, heading_error_rad, visible_lines, line_points_xy)
    or (None, None, 0, []) when lane lines cannot be reliably identified.
    """
    gray = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2GRAY)
    _, dark_mask = cv2.threshold(gray, black_threshold, 255, cv2.THRESH_BINARY_INV)
    dark_mask = cv2.bitwise_and(dark_mask, valid_mask)

    bev_h = bev_bgr.shape[0]
    min_run_px = max(2, int(round(min_tape_width_m / resolution)))
    max_run_px = max(min_run_px + 1, int(round(max_tape_width_m / resolution)))
    min_gap_m = lane_spacing * 0.72
    max_gap_m = lane_spacing * 1.28

    row_samples = []
    max_lines_seen = 0

    for row in range(0, bev_h, 2):
        active = np.flatnonzero(dark_mask[row])
        if active.size == 0:
            continue
        runs = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
        # Convert contiguous dark pixel runs into metric Y (left is +Y)
        y_positions = sorted(
            [
                y_max - float(np.mean(run)) * resolution
                for run in runs
                if min_run_px <= run.size <= max_run_px
            ],
            reverse=True,
        )
        if len(y_positions) < 2:
            continue

        x_g = x_max - row * resolution
        center_y = None
        lines_used = 0

        if len(y_positions) >= 3:
            triples = []
            for i in range(len(y_positions) - 2):
                for j in range(i + 1, len(y_positions) - 1):
                    for k in range(j + 1, len(y_positions)):
                        left_gap = y_positions[i] - y_positions[j]
                        right_gap = y_positions[j] - y_positions[k]
                        if not (min_gap_m <= left_gap <= max_gap_m and
                                min_gap_m <= right_gap <= max_gap_m):
                            continue
                        err = abs(left_gap - lane_spacing) + abs(right_gap - lane_spacing)
                        triples.append((err, y_positions[i], y_positions[j], y_positions[k]))
            if triples:
                _, y_left, y_mid, y_right = min(triples)
                if target_lane == 'left':
                    center_y = 0.5 * (y_left + y_mid)
                else:
                    center_y = 0.5 * (y_mid + y_right)
                lines_used = 3

        if center_y is None and len(y_positions) >= 2:
            pairs = []
            for i in range(len(y_positions) - 1):
                for j in range(i + 1, len(y_positions)):
                    gap = y_positions[i] - y_positions[j]
                    if min_gap_m <= gap <= max_gap_m:
                        mid = 0.5 * (y_positions[i] + y_positions[j])
                        ref = last_center_y if last_center_y is not None else 0.0
                        score = abs(mid - ref) + 0.25 * abs(gap - lane_spacing)
                        pairs.append((score, mid))
            if pairs:
                _, center_y = min(pairs)
                lines_used = 2

        if center_y is not None:
            row_samples.append((x_g, center_y))
            max_lines_seen = max(max_lines_seen, lines_used)

    if len(row_samples) < 6:
        return None, None, 0, []

    xs = np.array([pt[0] for pt in row_samples], dtype=np.float64)
    ys = np.array([pt[1] for pt in row_samples], dtype=np.float64)

    # Reject outlier rows relative to median fit
    med_y = float(np.median(ys))
    inliers = np.abs(ys - med_y) < 0.25
    if np.count_nonzero(inliers) < 6:
        return None, None, 0, []

    xs_in = xs[inliers]
    ys_in = ys[inliers]

    if np.ptp(xs_in) < 0.08:
        lateral_error = float(np.median(ys_in))
        heading_error = 0.0
    else:
        slope, intercept = np.polyfit(xs_in, ys_in, 1)
        lateral_error = float(slope * lookahead_x + intercept)
        heading_error = float(math.atan(slope))

    return lateral_error, heading_error, max_lines_seen, list(zip(xs_in.tolist(), ys_in.tolist()))


def transform_scan_to_corridor(
    ranges,
    angle_min,
    angle_increment,
    range_min,
    range_max,
    rot_base_from_sensor,
    trans_base_from_sensor,
    min_x_base=0.34,
    max_x_base=2.5,
    corridor_half_width=0.17,
    front_bumper_x=0.34,
):
    """
    Transform LaserScan rays into base_link and find closest obstacle inside forward corridor.

    Returns (clearance_m, closest_point_xyz_or_None).
    """
    rot = np.asarray(rot_base_from_sensor, dtype=np.float64)
    trans = np.asarray(trans_base_from_sensor, dtype=np.float64).reshape(3)

    best_clearance = math.inf
    best_point = None

    for idx, dist in enumerate(ranges):
        if not math.isfinite(dist) or dist < range_min or dist > range_max:
            continue
        theta = angle_min + idx * angle_increment
        p_sensor = np.array([dist * math.cos(theta), dist * math.sin(theta), 0.0])
        p_base = rot @ p_sensor + trans
        x_b, y_b, z_b = float(p_base[0]), float(p_base[1]), float(p_base[2])
        if min_x_base <= x_b <= max_x_base and abs(y_b) <= corridor_half_width:
            clearance = max(0.0, x_b - front_bumper_x)
            if clearance < best_clearance:
                best_clearance = clearance
                best_point = (x_b, y_b, z_b)

    return best_clearance, best_point


def smoothstep_lane_change(start_s_progress, lane_shift):
    """Return smoothstep lateral offset (m) and slope d(y)/d(u) for normalized u in [0, 1]."""
    u = max(0.0, min(1.0, float(start_s_progress)))
    offset = lane_shift * (u * u * (3.0 - 2.0 * u))
    dy_du = lane_shift * (6.0 * u * (1.0 - u))
    d2y_du2 = lane_shift * (6.0 * (1.0 - 2.0 * u))
    return offset, dy_du, d2y_du2
