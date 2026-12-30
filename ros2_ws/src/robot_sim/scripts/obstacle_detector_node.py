#!/usr/bin/env python3
"""TF2-calibrated obstacle detection node supporting LaserScan and Range sensors."""

import math
import time

from geometry_msgs.msg import PointStamped
import numpy as np
from perception_geometry import quaternion_to_rotation_matrix, transform_scan_to_corridor
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, Range
from std_msgs.msg import Float32
from tf2_ros import Buffer, TransformException, TransformListener


class ObstacleDetectorNode(Node):
    """Transform ToF readings into base_link and publish lane-corridor clearance."""

    def __init__(self):
        super().__init__('obstacle_detector_node')
        self.declare_parameter('input_type', 'scan')
        self.declare_parameter('scan_topic', '/tof/scan')
        self.declare_parameter('range_topic', '/tof/range')
        self.declare_parameter('clearance_topic', '/perception/obstacle_distance')
        self.declare_parameter('obstacle_point_topic', '/environment/obstacle_point')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('fallback_sensor_frame', 'tof_link')
        self.declare_parameter('front_bumper_x', 0.34)
        self.declare_parameter('min_x_base', 0.34)
        self.declare_parameter('max_x_base', 2.50)
        self.declare_parameter('corridor_half_width', 0.17)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.last_warn_time = 0.0

        self.clearance_pub = self.create_publisher(
            Float32, self.get_parameter('clearance_topic').value, 10
        )
        self.point_pub = self.create_publisher(
            PointStamped, self.get_parameter('obstacle_point_topic').value, 10
        )

        input_type = self.get_parameter('input_type').value.strip().lower()
        if input_type == 'range':
            self.create_subscription(
                Range, self.get_parameter('range_topic').value, self.range_callback, 10
            )
            self.get_logger().info('Obstacle detector ready (Range mode).')
        else:
            self.create_subscription(
                LaserScan, self.get_parameter('scan_topic').value, self.scan_callback, 10
            )
            self.get_logger().info('Obstacle detector ready (LaserScan mode).')

    def _lookup_sensor_transform(self, source_frame):
        """Return (rot, trans) mapping source_frame -> base_frame, or None on TF delay."""
        base_frame = self.get_parameter('base_frame').value
        frame = source_frame or self.get_parameter('fallback_sensor_frame').value
        try:
            tf_stamped = self.tf_buffer.lookup_transform(
                base_frame, frame, rclpy.time.Time()
            )
        except TransformException as exc:
            now = time.monotonic()
            if now - self.last_warn_time >= 2.0:
                self.get_logger().warning(
                    f'Waiting for TF {base_frame} <- {frame}: {exc}'
                )
                self.last_warn_time = now
            return None
        q = tf_stamped.transform.rotation
        t = tf_stamped.transform.translation
        return quaternion_to_rotation_matrix(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z])

    def _publish_detection(self, clearance, point_xyz, stamp):
        """Publish corridor clearance and obstacle point in base_link."""
        dist_msg = Float32()
        dist_msg.data = float(clearance)
        self.clearance_pub.publish(dist_msg)

        if point_xyz is not None:
            pt = PointStamped()
            pt.header.stamp = stamp
            pt.header.frame_id = self.get_parameter('base_frame').value
            pt.point.x = float(point_xyz[0])
            pt.point.y = float(point_xyz[1])
            pt.point.z = float(point_xyz[2])
            self.point_pub.publish(pt)

    def scan_callback(self, msg):
        """Process Gazebo/2D LaserScan into base_link corridor clearance."""
        tf_data = self._lookup_sensor_transform(msg.header.frame_id)
        if tf_data is None:
            return
        rot, trans = tf_data
        clearance, pt = transform_scan_to_corridor(
            msg.ranges,
            msg.angle_min,
            msg.angle_increment,
            msg.range_min,
            msg.range_max,
            rot,
            trans,
            min_x_base=self.get_parameter('min_x_base').value,
            max_x_base=self.get_parameter('max_x_base').value,
            corridor_half_width=self.get_parameter('corridor_half_width').value,
            front_bumper_x=self.get_parameter('front_bumper_x').value,
        )
        self._publish_detection(clearance, pt, msg.header.stamp)

    def range_callback(self, msg):
        """Process single-point Range (e.g. physical VL53L0X) into base_link clearance."""
        tf_data = self._lookup_sensor_transform(msg.header.frame_id)
        if tf_data is None:
            return
        rot, trans = tf_data
        if not math.isfinite(msg.range) or msg.range < msg.min_range or msg.range > msg.max_range:
            self._publish_detection(math.inf, None, msg.header.stamp)
            return
        clearance, pt = transform_scan_to_corridor(
            [msg.range],
            0.0,
            0.0,
            msg.min_range,
            msg.max_range,
            rot,
            trans,
            min_x_base=self.get_parameter('min_x_base').value,
            max_x_base=self.get_parameter('max_x_base').value,
            corridor_half_width=self.get_parameter('corridor_half_width').value,
            front_bumper_x=self.get_parameter('front_bumper_x').value,
        )
        self._publish_detection(clearance, pt, msg.header.stamp)


def main(args=None):
    """Entry point for obstacle detector node."""
    rclpy.init(args=args)
    node = ObstacleDetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
