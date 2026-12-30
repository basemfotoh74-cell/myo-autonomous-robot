#!/usr/bin/env python3
"""Rectify physical camera frames and print lane perception measurements."""
import copy
import math
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import Vector3Stamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


class LanePreviewSupport(Node):
    def __init__(self):
        super().__init__('lane_preview_support')
        self.bridge = CvBridge()
        self.calibration_key = None
        self.maps = None
        self.rectified_info = None
        self.last_print = 0.0
        self.rectified_pub = self.create_publisher(Image, '/camera/color/image_rect', 2)
        self.info_pub = self.create_publisher(CameraInfo, '/camera/color/camera_info_rect', 2)
        self.create_subscription(CameraInfo, '/camera/color/camera_info', self.info_callback, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/color/image_raw', self.image_callback, qos_profile_sensor_data)
        self.create_subscription(Vector3Stamped, '/perception/lane_error', self.error_callback, 10)

    def info_callback(self, msg):
        if msg.k[0] <= 0 or msg.k[4] <= 0 or msg.p[0] <= 0 or msg.p[5] <= 0:
            return
        key = (msg.width, msg.height, tuple(msg.k), tuple(msg.d), tuple(msg.r), tuple(msg.p))
        if key == self.calibration_key:
            return
        camera_matrix = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        rectified_matrix = np.asarray(msg.p, dtype=np.float64).reshape(3, 4)[:, :3]
        rectification = np.asarray(msg.r, dtype=np.float64).reshape(3, 3)
        self.maps = cv2.initUndistortRectifyMap(camera_matrix, np.asarray(msg.d), rectification,
                                                rectified_matrix, (msg.width, msg.height), cv2.CV_16SC2)
        self.rectified_info = copy.deepcopy(msg)
        self.rectified_info.k = rectified_matrix.ravel().tolist()
        self.rectified_info.d = [0.0] * len(msg.d)
        self.rectified_info.r = np.eye(3).ravel().tolist()
        self.calibration_key = key
        self.get_logger().info('Loaded calibrated RGB rectification.')

    def image_callback(self, msg):
        if self.maps is None or (msg.width, msg.height) != (self.rectified_info.width, self.rectified_info.height):
            return
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        rectified = cv2.remap(image, *self.maps, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(200, 200, 200))
        output = self.bridge.cv2_to_imgmsg(rectified, encoding='bgr8')
        output.header = msg.header
        self.rectified_info.header = msg.header
        self.info_pub.publish(self.rectified_info)
        self.rectified_pub.publish(output)

    def error_callback(self, msg):
        now = time.monotonic()
        if now - self.last_print < 1.0:
            return
        self.last_print = now
        lines = int(msg.vector.z)
        if lines < 2:
            self.get_logger().info('Lane lost | lines: 0 | aim at both black tape lines')
            return
        self.get_logger().info(f'Lane error: {100 * msg.vector.x:+.1f} cm | '
                               f'Heading error: {math.degrees(msg.vector.y):+.1f} deg | Lines: {lines}')


def main():
    rclpy.init()
    node = LanePreviewSupport()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
