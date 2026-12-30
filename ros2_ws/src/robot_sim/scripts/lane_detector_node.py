#!/usr/bin/env python3
"""TF2-calibrated camera lane detection node using Lab 3.0 ground projection."""

import time

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Vector3Stamped
import numpy as np
from perception_geometry import (
    build_bev_warp_matrix,
    compute_bev_valid_mask,
    detect_lane_from_bev,
    quaternion_to_rotation_matrix,
)
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


class LaneDetectorNode(Node):
    """Project camera frames onto ground plane via TF2+CameraInfo and measure lane error."""

    def __init__(self):
        super().__init__('lane_detector_node')
        self.declare_parameter('image_topic', '/camera/color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/color/camera_info')
        self.declare_parameter('target_lane_topic', '/planning/target_lane')
        self.declare_parameter('lane_error_topic', '/perception/lane_error')
        self.declare_parameter('debug_image_topic', '/perception/lane_debug_image')
        self.declare_parameter('ground_frame', 'base_footprint')
        self.declare_parameter('camera_frame', 'camera_optical_frame')
        self.declare_parameter('black_threshold', 85)
        self.declare_parameter('bev_x_min', 0.35)
        self.declare_parameter('bev_x_max', 1.35)
        self.declare_parameter('bev_y_min', -0.75)
        self.declare_parameter('bev_y_max', 0.75)
        self.declare_parameter('bev_resolution', 0.005)
        self.declare_parameter('lookahead_x', 0.75)
        self.declare_parameter('lane_spacing', 0.44)

        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.target_lane = 'right'
        self.camera_matrix = None
        self.img_size = None
        self.cached_tf_key = None
        self.h_bev_to_img = None
        self.bev_size = None
        self.valid_mask = None
        self.last_center_y = None
        self.last_warn_time = 0.0

        self.error_pub = self.create_publisher(
            Vector3Stamped, self.get_parameter('lane_error_topic').value, 10
        )
        self.debug_pub = self.create_publisher(
            Image, self.get_parameter('debug_image_topic').value, 10
        )

        self.create_subscription(
            CameraInfo,
            self.get_parameter('camera_info_topic').value,
            self.camera_info_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            String,
            self.get_parameter('target_lane_topic').value,
            self.target_lane_callback,
            10,
        )
        self.create_subscription(
            Image,
            self.get_parameter('image_topic').value,
            self.image_callback,
            qos_profile_sensor_data,
        )
        self.get_logger().info('Lane detector node ready (awaiting CameraInfo and TF2).')

    def target_lane_callback(self, msg):
        """Update requested lane ('right' or 'left')."""
        lane = msg.data.strip().lower()
        if lane in {'left', 'right'} and lane != self.target_lane:
            self.target_lane = lane
            self.last_center_y = None

    def camera_info_callback(self, msg):
        """Store camera intrinsic matrix K and resolution from CameraInfo."""
        k = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        if k[0, 0] <= 0.0 or k[1, 1] <= 0.0:
            return
        self.camera_matrix = k
        self.img_size = (int(msg.width), int(msg.height))
        if msg.header.frame_id:
            self._camera_frame_from_info = msg.header.frame_id

    def _ensure_bev_homography(self):
        """Rebuild BEV warp matrix from TF2 + CameraInfo if mount or intrinsics changed."""
        if self.camera_matrix is None or self.img_size is None:
            return False

        ground_frame = self.get_parameter('ground_frame').value
        camera_frame = getattr(
            self,
            '_camera_frame_from_info',
            self.get_parameter('camera_frame').value,
        )
        try:
            tf_stamped = self.tf_buffer.lookup_transform(
                ground_frame, camera_frame, rclpy.time.Time()
            )
        except TransformException as exc:
            now = time.monotonic()
            if now - self.last_warn_time >= 2.0:
                self.get_logger().warning(
                    f'Waiting for TF {ground_frame} <- {camera_frame}: {exc}'
                )
                self.last_warn_time = now
            return False

        t = tf_stamped.transform.translation
        q = tf_stamped.transform.rotation
        tf_key = (
            round(t.x, 5),
            round(t.y, 5),
            round(t.z, 5),
            round(q.x, 5),
            round(q.y, 5),
            round(q.z, 5),
            round(q.w, 5),
            self.img_size,
            float(self.camera_matrix[0, 0]),
        )
        if tf_key == self.cached_tf_key and self.h_bev_to_img is not None:
            return True

        rot = quaternion_to_rotation_matrix(q.x, q.y, q.z, q.w)
        trans = np.array([t.x, t.y, t.z], dtype=np.float64)
        x_min = self.get_parameter('bev_x_min').value
        x_max = self.get_parameter('bev_x_max').value
        y_min = self.get_parameter('bev_y_min').value
        y_max = self.get_parameter('bev_y_max').value
        res = self.get_parameter('bev_resolution').value

        self.h_bev_to_img, self.bev_size = build_bev_warp_matrix(
            self.camera_matrix,
            rot,
            trans,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            resolution=res,
            ground_z=0.0,
        )
        self.valid_mask = compute_bev_valid_mask(
            self.h_bev_to_img,
            self.bev_size,
            self.img_size,
            rot,
            trans,
            x_max=x_max,
            y_max=y_max,
            resolution=res,
            ground_z=0.0,
        )
        self.cached_tf_key = tf_key
        self.get_logger().info(
            f'Updated BEV homography for {camera_frame} -> {ground_frame} '
            f'(cam xyz=({t.x:.3f}, {t.y:.3f}, {t.z:.3f})).'
        )
        return True

    def image_callback(self, msg):
        """Warp image into ground-plane BEV, detect target lane, and publish metric errors."""
        if not self._ensure_bev_homography():
            return

        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as exc:
            self.get_logger().error(f'Image conversion failed: {exc}')
            return

        bev = cv2.warpPerspective(
            bgr,
            self.h_bev_to_img,
            self.bev_size,
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(200, 200, 200),
        )

        x_max = self.get_parameter('bev_x_max').value
        y_max = self.get_parameter('bev_y_max').value
        res = self.get_parameter('bev_resolution').value
        lookahead_x = self.get_parameter('lookahead_x').value

        lat_err, head_err, visible_lines, pts = detect_lane_from_bev(
            bev,
            self.valid_mask,
            target_lane=self.target_lane,
            black_threshold=self.get_parameter('black_threshold').value,
            x_max=x_max,
            y_max=y_max,
            resolution=res,
            lookahead_x=lookahead_x,
            lane_spacing=self.get_parameter('lane_spacing').value,
            last_center_y=self.last_center_y,
        )

        out = Vector3Stamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = 'base_link'
        if lat_err is None:
            out.vector.x = 0.0
            out.vector.y = 0.0
            out.vector.z = 0.0
            self.last_center_y = None
        else:
            out.vector.x = float(lat_err)
            out.vector.y = float(head_err)
            out.vector.z = float(visible_lines)
            self.last_center_y = float(lat_err)
        self.error_pub.publish(out)

        if self.debug_pub.get_subscription_count() > 0:
            self._publish_debug_image(bev, msg.header, pts, lat_err, x_max, y_max, res)

    def _publish_debug_image(self, bev, header, pts, lat_err, x_max, y_max, res):
        """Render BEV debug overlay showing detected lane centerline."""
        vis = bev.copy()
        center_col = int(round(y_max / res))
        cv2.line(vis, (center_col, 0), (center_col, vis.shape[0] - 1), (255, 0, 0), 1)
        for xg, yg in pts:
            col = int(round((y_max - yg) / res))
            row = int(round((x_max - xg) / res))
            if 0 <= col < vis.shape[1] and 0 <= row < vis.shape[0]:
                cv2.circle(vis, (col, row), 2, (0, 255, 0), -1)
        label = (
            f'lane={self.target_lane} LOST'
            if lat_err is None
            else f'lane={self.target_lane} y={lat_err:+.3f}m'
        )
        cv2.putText(vis, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        try:
            img_msg = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
            img_msg.header = header
            self.debug_pub.publish(img_msg)
        except CvBridgeError:
            pass


def main(args=None):
    """Entry point for lane detector node."""
    rclpy.init(args=args)
    node = LaneDetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
