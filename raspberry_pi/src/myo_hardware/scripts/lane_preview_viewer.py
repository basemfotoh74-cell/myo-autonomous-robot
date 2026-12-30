#!/usr/bin/env python3
"""Display the calibrated camera and metric bird's-eye lane image side by side."""
import math
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import Vector3Stamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class LanePreviewViewer(Node):
    def __init__(self):
        super().__init__('lane_preview_viewer')
        self.bridge = CvBridge()
        self.frames = {}
        self.last_error = None
        self.last_error_time = 0.0
        self.window = 'Myo - Live lane camera'
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, 1000, 460)
        self.create_subscription(Image, '/camera/color/image_rect',
                                 lambda msg: self.store_frame('camera', msg), qos_profile_sensor_data)
        self.create_subscription(Image, '/perception/lane_debug_image',
                                 lambda msg: self.store_frame('bev', msg), qos_profile_sensor_data)
        self.create_subscription(Vector3Stamped, '/perception/lane_error', self.store_error, 10)
        self.create_timer(0.2, self.draw)

    def store_frame(self, name, msg):
        self.frames[name] = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def store_error(self, msg):
        self.last_error = msg.vector
        self.last_error_time = time.monotonic()

    def draw(self):
        canvas = np.full((460, 1000, 3), 245, dtype=np.uint8)
        for name, title, x in (('camera', 'Calibrated camera', 0), ('bev', 'Bird’s-eye lane view', 500)):
            frame = self.frames.get(name)
            cv2.putText(canvas, title, (x + 12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2, cv2.LINE_AA)
            if frame is not None:
                height, width = frame.shape[:2]
                scale = min(500 / width, 375 / height)
                resized = cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
                left = x + (500 - resized.shape[1]) // 2
                top = 40 + (375 - resized.shape[0]) // 2
                canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        value = self.last_error
        if value is None or time.monotonic() - self.last_error_time > 2:
            text = 'Waiting for lane messages...'
            color = (95, 95, 95)
        elif value.z < 2:
            text = 'Lane lost - position both black tape lines in the image'
            color = (30, 30, 190)
        else:
            text = f'Lateral error {100 * value.x:+.1f} cm   Heading {math.degrees(value.y):+.1f} deg   Lines {int(value.z)}'
            color = (20, 115, 35)
        cv2.putText(canvas, text, (15, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        cv2.imshow(self.window, canvas)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            rclpy.try_shutdown()


def main():
    rclpy.init()
    node = LanePreviewViewer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
