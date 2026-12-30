#!/usr/bin/env python3
"""2D EKF localization node fusing rear-wheel odometry and MPU6050 IMU."""

import math

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
import numpy as np
from perception_geometry import (
    quaternion_to_rotation_matrix,
    wrap_angle,
    yaw_from_quaternion,
)
import rclpy
from rclpy.executors import ExternalShutdownException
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
        self.declare_parameter('use_measurement_covariance', False)
        self.declare_parameter('imu_timeout_s', 0.25)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)

        # EKF state: [x, y, yaw]
        self.state = np.zeros(3, dtype=np.float64)
        self.cov = np.diag([1e-3, 1e-3, 1e-3])
        self.last_predict_sec = None
        self.latest_v = 0.0
        self.latest_omega = 0.0
        self.latest_v_variance = 0.0
        self.latest_omega_variance = 0.0
        self.imu_active = False
        self.imu_initial_yaw = None
        self.last_imu_sec = None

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
        if dt <= 0.0:
            return
        if dt > 0.5:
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
        if self.get_parameter('use_measurement_covariance').value:
            control_jacobian = dt * np.array([
                [math.cos(yaw), 0.0], [math.sin(yaw), 0.0], [0.0, 1.0],
            ])
            rate_covariance = np.diag([self.latest_v_variance, self.latest_omega_variance])
            q_mat += control_jacobian @ rate_covariance @ control_jacobian.T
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
        gyro_covariance = np.asarray(msg.angular_velocity_covariance).reshape(3, 3)
        self.latest_omega_variance = self._variance(
            float(r_bi[2] @ gyro_covariance @ r_bi[2].T), 0.01**2,
        )
        self.imu_active = True
        self.last_imu_sec = stamp_sec

        self._predict(stamp_sec)

        q = msg.orientation
        q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
        if msg.orientation_covariance[0] >= 0.0 and q_norm > 0.5:
            r_imu_world = quaternion_to_rotation_matrix(q.x, q.y, q.z, q.w)
            r_base_world = r_imu_world @ r_bi.T
            yaw_world = math.atan2(r_base_world[1, 0], r_base_world[0, 0])
            if self.imu_initial_yaw is None:
                self.imu_initial_yaw = yaw_world
            rel_yaw = wrap_angle(yaw_world - self.imu_initial_yaw)
            yaw_std = self.get_parameter('imu_yaw_noise_std').value
            if self.get_parameter('use_measurement_covariance').value:
                yaw_std = math.sqrt(self._variance(msg.orientation_covariance[8], yaw_std**2))
            self._update_yaw(rel_yaw, yaw_std)

    @staticmethod
    def _variance(measured, default):
        return measured if math.isfinite(measured) and measured > 0.0 else default

    def odom_callback(self, msg):
        """Update linear speed from wheel encoders and publish fused odometry + TF."""
        stamp_sec = self._stamp_to_sec(msg.header.stamp)
        using_covariance = self.get_parameter('use_measurement_covariance').value
        if using_covariance:
            self.imu_active = (
                self.last_imu_sec is not None
                and stamp_sec - self.last_imu_sec <= self.get_parameter('imu_timeout_s').value
            )
        self.latest_v = float(msg.twist.twist.linear.x)
        self.latest_v_variance = self._variance(msg.twist.covariance[0], 0.01**2)
        if not self.imu_active:
            self.latest_omega = float(msg.twist.twist.angular.z)
            self.latest_omega_variance = self._variance(msg.twist.covariance[35], 0.03**2)

        self._predict(stamp_sec)

        if not self.imu_active or (using_covariance and self.imu_initial_yaw is None):
            q = msg.pose.pose.orientation
            odom_yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
            yaw_std = self.get_parameter('odom_yaw_noise_std').value
            if using_covariance:
                # Encoder yaw and the wheel-driven prediction are correlated.
                yaw_std = math.sqrt(max(yaw_std**2, self._variance(msg.pose.covariance[35], yaw_std**2)))
            self._update_yaw(odom_yaw, yaw_std)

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
        if self.get_parameter('use_measurement_covariance').value:
            axes = [0, 1, 5]
            pose_covariance = np.eye(6) * 1e6
            pose_covariance[np.ix_(axes, axes)] = self.cov
            odom.pose.covariance = pose_covariance.ravel().tolist()
            twist_covariance = np.eye(6) * 1e6
            twist_covariance[0, 0] = self.latest_v_variance
            twist_covariance[5, 5] = self.latest_omega_variance
            odom.twist.covariance = twist_covariance.ravel().tolist()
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
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
