#!/usr/bin/env python3
"""2D EKF localization node fusing rear-wheel odometry and MPU6050 IMU."""

import math
import time

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
import numpy as np
from perception_geometry import (
    quaternion_to_rotation_matrix,
    wrap_angle,
    yaw_from_quaternion,
)
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener


class LocalizationNode(Node):
    """Fuse wheel odometry and IMU measurements into /odometry/filtered and TF."""

    def __init__(self):
        super().__init__('localization_node')
        self.declare_parameter('odom_topic', '/diff_drive_base_controller/odom')
        self.declare_parameter('imu_topic', '/imu')
        self.declare_parameter('filtered_odom_topic', '/odometry/filtered')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('imu_yaw_noise_std', 0.03)
        self.declare_parameter('odom_yaw_noise_std', 0.25)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)

        # EKF state: [x, y, yaw]
        self.state = np.zeros(3, dtype=np.float64)
        self.cov = np.diag([1e-3, 1e-3, 1e-3])
        self.last_predict_sec = None
        self.latest_v = 0.0
        self.latest_omega = 0.0
        self.imu_active = False
        self.imu_orientation_valid = False
        self.last_imu_time = None
        self.imu_initial_yaw = None

        self.odom_pub = self.create_publisher(
            Odometry, self.get_parameter('filtered_odom_topic').value, 10
        )
        self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value, self.odom_callback, 10
        )
        self.create_subscription(
            Imu, self.get_parameter('imu_topic').value, self.imu_callback, 20
        )
        self.get_logger().info('Localization EKF node started (fusing wheel odom + IMU).')

    def _stamp_to_sec(self, stamp):
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def _predict(self, stamp_sec):
        """Propagate EKF state [x, y, yaw] forward to stamp_sec."""
        if self.last_predict_sec is None:
            self.last_predict_sec = stamp_sec
            return
        dt = stamp_sec - self.last_predict_sec
        if dt <= 0.0 or dt > 0.5:
            self.last_predict_sec = stamp_sec
            return
        self.last_predict_sec = stamp_sec

        yaw = self.state[2]
        v = self.latest_v
        w = self.latest_omega

        self.state[0] += v * math.cos(yaw) * dt
        self.state[1] += v * math.sin(yaw) * dt
        self.state[2] = wrap_angle(yaw + w * dt)

        f_mat = np.array(
            [
                [1.0, 0.0, -v * math.sin(yaw) * dt],
                [0.0, 1.0, v * math.cos(yaw) * dt],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q_mat = np.diag([0.002 * dt, 0.002 * dt, (0.01 if self.imu_active else 0.04) * dt])
        self.cov = f_mat @ self.cov @ f_mat.T + q_mat

    def _update_yaw(self, yaw_meas, noise_std):
        """Scalar Kalman update on yaw state with angle wrapping."""
        innov = wrap_angle(yaw_meas - self.state[2])
        r_var = noise_std * noise_std
        s_var = self.cov[2, 2] + r_var
        k_gain = self.cov[:, 2] / s_var
        self.state = self.state + k_gain * innov
        self.state[2] = wrap_angle(self.state[2])
        self.cov = self.cov - np.outer(k_gain, self.cov[2, :])

    def _imu_rot_to_base(self, frame_id):
        """Look up rotation matrix from imu frame to base_link."""
        base_frame = self.get_parameter('base_frame').value
        if not frame_id or frame_id == base_frame:
            return np.eye(3, dtype=np.float64)
        try:
            tf_stamped = self.tf_buffer.lookup_transform(
                base_frame, frame_id, rclpy.time.Time()
            )
            q = tf_stamped.transform.rotation
            return quaternion_to_rotation_matrix(q.x, q.y, q.z, q.w)
        except TransformException:
            return np.eye(3, dtype=np.float64)

    def imu_callback(self, msg):
        """Rotate IMU gyro/orientation into base_link and update EKF heading."""
        stamp_sec = self._stamp_to_sec(msg.header.stamp)
        r_bi = self._imu_rot_to_base(msg.header.frame_id)
        gyro_imu = np.array(
            [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z],
            dtype=np.float64,
        )
        gyro_base = r_bi @ gyro_imu
        self.latest_omega = float(gyro_base[2])
        self.imu_active = True
        self.last_imu_time = time.monotonic()

        self._predict(stamp_sec)

        q = msg.orientation
        q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
        self.imu_orientation_valid = msg.orientation_covariance[0] >= 0.0 and q_norm > 0.5
        if self.imu_orientation_valid:
            r_imu_world = quaternion_to_rotation_matrix(q.x, q.y, q.z, q.w)
            r_base_world = r_imu_world @ r_bi.T
            yaw_world = math.atan2(r_base_world[1, 0], r_base_world[0, 0])
            if self.imu_initial_yaw is None:
                self.imu_initial_yaw = yaw_world
            rel_yaw = wrap_angle(yaw_world - self.imu_initial_yaw)
            self._update_yaw(rel_yaw, self.get_parameter('imu_yaw_noise_std').value)

    def odom_callback(self, msg):
        """Update linear speed from wheel encoders and publish fused odometry + TF."""
        stamp_sec = self._stamp_to_sec(msg.header.stamp)
        if self.last_imu_time is None or time.monotonic() - self.last_imu_time > 0.3:
            self.imu_active = False
            self.imu_orientation_valid = False
        self.latest_v = float(msg.twist.twist.linear.x)
        if not self.imu_active:
            self.latest_omega = float(msg.twist.twist.angular.z)

        self._predict(stamp_sec)

        if not self.imu_orientation_valid:
            q = msg.pose.pose.orientation
            odom_yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
            self._update_yaw(odom_yaw, self.get_parameter('odom_yaw_noise_std').value)

        self._publish_odometry(msg.header.stamp)

    def _publish_odometry(self, stamp):
        """Publish /odometry/filtered and optional odom -> base_link TF."""
        odom_frame = self.get_parameter('odom_frame').value
        base_frame = self.get_parameter('base_frame').value
        x, y, yaw = float(self.state[0]), float(self.state[1]), float(self.state[2])
        qz = math.sin(yaw * 0.5)
        qw = math.cos(yaw * 0.5)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = odom_frame
        odom.child_frame_id = base_frame
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = float(self.latest_v)
        odom.twist.twist.angular.z = float(self.latest_omega)
        self.odom_pub.publish(odom)

        if self.get_parameter('publish_tf').value:
            tf_msg = TransformStamped()
            tf_msg.header.stamp = stamp
            tf_msg.header.frame_id = odom_frame
            tf_msg.child_frame_id = base_frame
            tf_msg.transform.translation.x = x
            tf_msg.transform.translation.y = y
            tf_msg.transform.rotation.z = qz
            tf_msg.transform.rotation.w = qw
            self.tf_broadcaster.sendTransform(tf_msg)


def main(args=None):
    """Entry point for localization EKF node."""
    rclpy.init(args=args)
    node = LocalizationNode()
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
