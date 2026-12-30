"""Unit tests for TF2-calibrated lane projection, ToF corridor filtering, and lane shifts."""

import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).parents[1] / 'scripts'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from perception_geometry import (  # noqa: E402
    build_bev_warp_matrix,
    compute_bev_valid_mask,
    compute_ground_to_image_homography,
    detect_lane_from_bev,
    smoothstep_lane_change,
    transform_scan_to_corridor,
)


def make_camera_rotation(pitch_rad, yaw_rad=0.0):
    """Return R_ground_from_cam for optical frame (+Z forward, +X right, +Y down)."""
    # Base optical orientation when camera points along +X_ground with zero pitch:
    # cam +X -> -Y_g, cam +Y -> -Z_g, cam +Z -> +X_g
    r_opt = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    r_pitch = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    r_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return r_yaw @ r_pitch @ r_opt


def render_synthetic_road(
    camera_matrix,
    rot_ground_from_cam,
    trans_ground_from_cam,
    tape_ys,
    tape_width=0.04,
    img_size=(640, 480),
):
    """Render a synthetic top-down road into the camera view using exact projection."""
    img_w, img_h = img_size
    img = np.full((img_h, img_w, 3), 185, dtype=np.uint8)
    h_g2i = compute_ground_to_image_homography(
        camera_matrix, rot_ground_from_cam, trans_ground_from_cam, ground_z=0.0
    )

    for y_center in tape_ys:
        pts_ground = np.array(
            [
                [0.25, y_center - tape_width / 2.0, 1.0],
                [0.25, y_center + tape_width / 2.0, 1.0],
                [2.20, y_center + tape_width / 2.0, 1.0],
                [2.20, y_center - tape_width / 2.0, 1.0],
            ],
            dtype=np.float64,
        )
        proj = (h_g2i @ pts_ground.T).T
        uv = (proj[:, :2] / proj[:, 2:3]).astype(np.int32)
        cv2.fillPoly(img, [uv], (10, 10, 10))
    return img


class TestCameraInvariance(unittest.TestCase):
    """Verify lane offset measurements remain accurate when camera mount moves."""

    def setUp(self):
        self.k = np.array(
            [[554.4, 0.0, 320.0], [0.0, 554.4, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def _measure(self, cam_xyz, pitch_rad, tape_ys, target_lane):
        rot = make_camera_rotation(pitch_rad)
        trans = np.array(cam_xyz, dtype=np.float64)
        img = render_synthetic_road(self.k, rot, trans, tape_ys)
        h_bev, bev_size = build_bev_warp_matrix(self.k, rot, trans)
        mask = compute_bev_valid_mask(h_bev, bev_size, (640, 480), rot, trans)
        bev = cv2.warpPerspective(
            img,
            h_bev,
            bev_size,
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(200, 200, 200),
        )
        return detect_lane_from_bev(bev, mask, target_lane=target_lane)

    def test_recovers_right_and_left_lanes_from_default_mount(self):
        # Robot centered on divider (y=0); tapes at -0.44, 0.0, +0.44
        lat_r, head_r, n_r, _ = self._measure(
            [0.29, 0.0, 0.33], 0.3054, (-0.44, 0.0, 0.44), 'right'
        )
        lat_l, head_l, n_l, _ = self._measure(
            [0.29, 0.0, 0.33], 0.3054, (-0.44, 0.0, 0.44), 'left'
        )
        self.assertEqual(n_r, 3)
        self.assertEqual(n_l, 3)
        self.assertAlmostEqual(lat_r, -0.22, delta=0.025)
        self.assertAlmostEqual(lat_l, 0.22, delta=0.025)
        self.assertAlmostEqual(head_r, 0.0, delta=0.04)
        self.assertAlmostEqual(head_l, 0.0, delta=0.04)

    def test_invariant_to_relocated_offcenter_and_steeper_camera(self):
        # Camera moved higher, further back, off-center laterally (+0.08 m), steeper tilt
        lat_err, head_err, n_lines, _ = self._measure(
            [0.18, 0.08, 0.42], 0.42, (-0.22, 0.22), 'right'
        )
        self.assertEqual(n_lines, 2)
        self.assertAlmostEqual(lat_err, 0.0, delta=0.025)
        self.assertAlmostEqual(head_err, 0.0, delta=0.04)

    def test_detects_task_lanes_at_new_chassis_mount(self):
        # Convert the new base_link camera height into base_footprint coordinates.
        camera_xyz = [0.25, 0.0, 0.145 + 0.0507]
        task1_error, _, task1_lines, _ = self._measure(
            camera_xyz, 0.3054, (-0.22, 0.22), 'right'
        )
        task2_error, _, task2_lines, _ = self._measure(
            camera_xyz, 0.3054, (-0.44, 0.0, 0.44), 'right'
        )

        self.assertEqual(task1_lines, 2)
        self.assertEqual(task2_lines, 3)
        self.assertAlmostEqual(task1_error, 0.0, delta=0.025)
        self.assertAlmostEqual(task2_error, -0.22, delta=0.025)


class TestToFCorridorFiltering(unittest.TestCase):
    """Verify ToF cone rejection of adjacent-lane obstacles across ToF mounts."""

    def test_filters_adjacent_lane_obstacle_from_25deg_cone(self):
        angles = np.linspace(-0.218, 0.218, 11)
        # Put an obstacle at x=1.2 m, y=+0.35 m (adjacent lane), outside 0.17 m corridor
        ranges = [
            1.2 / math.cos(a) if abs(1.2 * math.tan(a) - 0.35) < 0.10 else math.inf
            for a in angles
        ]
        rot = np.eye(3)
        trans = np.array([0.335, 0.0, 0.07])
        clearance, pt = transform_scan_to_corridor(
            ranges, -0.218, angles[1] - angles[0], 0.03, 2.0, rot, trans
        )
        self.assertTrue(math.isinf(clearance))
        self.assertIsNone(pt)

    def test_detects_inline_obstacle_even_when_tof_mounted_offcenter(self):
        # ToF mounted off-center at y=+0.08 m and yawed slightly right (-0.08 rad)
        yaw = -0.08
        rot = np.array(
            [
                [math.cos(yaw), -math.sin(yaw), 0.0],
                [math.sin(yaw), math.cos(yaw), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        trans = np.array([0.20, 0.08, 0.12])
        # Obstacle straight ahead of ToF at range 1.0 m -> y_base ~ 0.08 - 0.08 = 0.0 m
        clearance, pt = transform_scan_to_corridor(
            [1.0], 0.0, 0.0, 0.03, 2.0, rot, trans, min_x_base=0.34, front_bumper_x=0.34
        )
        self.assertIsNotNone(pt)
        self.assertAlmostEqual(clearance, 0.20 + math.cos(yaw) - 0.34, delta=0.02)


class TestLaneChangeGeometry(unittest.TestCase):
    """Verify smoothstep lateral offset and boundary slopes."""

    def test_smoothstep_endpoints_and_midpoint(self):
        y0, dy0, _ = smoothstep_lane_change(0.0, 0.44)
        ym, _, _ = smoothstep_lane_change(0.5, 0.44)
        y1, dy1, _ = smoothstep_lane_change(1.0, 0.44)

        self.assertAlmostEqual(y0, 0.0)
        self.assertAlmostEqual(dy0, 0.0)
        self.assertAlmostEqual(ym, 0.22)
        self.assertAlmostEqual(y1, 0.44)
        self.assertAlmostEqual(dy1, 0.0)


if __name__ == '__main__':
    unittest.main()
