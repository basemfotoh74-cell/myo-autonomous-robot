#!/usr/bin/env python3
"""Closed-loop motion controller and Task 1/Task 2 obstacle-avoidance state machine."""

import math
import time

from geometry_msgs.msg import TwistStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from perception_geometry import (
    smoothstep_lane_change,
    wrap_angle,
    yaw_from_quaternion,
)
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, String


class MotionControllerNode(Node):
    """Follow camera lanes and execute smooth IMU/odom-assisted lane changes."""

    def __init__(self):
        super().__init__('motion_controller_node')
        self.declare_parameter('lane_error_topic', '/perception/lane_error')
        self.declare_parameter('obstacle_topic', '/perception/obstacle_distance')
        self.declare_parameter('odom_topic', '/odometry/filtered')
        self.declare_parameter('target_lane_topic', '/planning/target_lane')
        self.declare_parameter('cmd_vel_topic', '/diff_drive_base_controller/cmd_vel')

        self.declare_parameter('linear_speed', 0.25)
        self.declare_parameter('min_linear_speed', 0.12)
        self.declare_parameter('max_angular_speed', 1.0)
        self.declare_parameter('lateral_gain', 2.4)
        self.declare_parameter('heading_gain', 1.6)
        self.declare_parameter('yaw_rate_damping', 0.0)
        self.declare_parameter('linear_acceleration', 0.0)
        self.declare_parameter('angular_acceleration', 0.0)
        self.declare_parameter('finish_from_tape', False)

        self.declare_parameter('obstacle_trigger_distance', 0.95)
        self.declare_parameter('obstacle_clear_distance', 1.15)
        self.declare_parameter('lane_shift_distance', 0.44)
        self.declare_parameter('lane_change_length', 0.95)
        self.declare_parameter('lane_change_yaw_gain', 2.2)
        self.declare_parameter('lane_change_lateral_gain', 2.0)

        self.declare_parameter('alignment_tolerance_m', 0.05)
        self.declare_parameter('alignment_time', 0.4)
        self.declare_parameter('brief_loss_grace_sec', 0.5)
        self.declare_parameter('track_finish_distance', 9.3)
        self.declare_parameter('sensor_timeout_sec', 0.6)

        self.target_lane = 'right'
        self.obstacle_stage = 0
        self.left_lane_armed = False
        self.aligned_since = None

        self.lane_lat_err = 0.0
        self.lane_head_err = 0.0
        self.visible_lines = 0
        self.last_lane_msg_time = None
        self.last_valid_lane_time = None
        self.finished = False

        self.latest_clearance = math.inf
        self.odom_x = None
        self.odom_y = None
        self.odom_yaw = None
        self.prev_odom_xy = None
        self.traveled_distance = 0.0
        self.last_odom_time = 0.0
        self.yaw_rate = 0.0
        self.drive_enabled = False
        self.last_output_time = time.monotonic()
        self.last_linear = 0.0
        self.last_angular = 0.0
        self.finish_samples = []
        self.confirmed_end = None
        self.last_end_confirmation = float('-inf')
        self.finish_goal = None
        self.finish_heading = None
        self.finish_started = None

        self.lane_change_active = False
        self.lc_start_x = 0.0
        self.lc_start_y = 0.0
        self.lc_start_yaw = 0.0
        self.lc_shift = 0.0
        self.last_status_log = 0.0

        self.cmd_pub = self.create_publisher(
            TwistStamped, self.get_parameter('cmd_vel_topic').value, 10
        )
        self.target_lane_pub = self.create_publisher(
            String, self.get_parameter('target_lane_topic').value, 10
        )
        self.enable_pub = self.create_publisher(Bool, '/hardware/enable_motors', 1)
        self.finish_pub = self.create_publisher(Vector3Stamped, '/hardware/finish_approach', 1)
        self.create_subscription(Bool, '/hardware/drive_enabled', self.drive_enabled_callback, 1)
        self.create_subscription(Vector3Stamped, '/perception/tape_end', self.tape_end_callback, 1)

        self.create_subscription(
            Vector3Stamped,
            self.get_parameter('lane_error_topic').value,
            self.lane_error_callback,
            10,
        )
        self.create_subscription(
            Float32,
            self.get_parameter('obstacle_topic').value,
            self.obstacle_callback,
            10,
        )
        self.create_subscription(
            Odometry,
            self.get_parameter('odom_topic').value,
            self.odom_callback,
            10,
        )
        self.control_timer = self.create_timer(1.0 / 30.0, self.control_loop)
        self._publish_target_lane()
        self.get_logger().info('Motion controller node active at 30 Hz.')

    def _publish_target_lane(self):
        msg = String()
        msg.data = self.target_lane
        self.target_lane_pub.publish(msg)

    def odom_callback(self, msg):
        """Track fused pose and cumulative distance traveled."""
        pos = msg.pose.pose.position
        q = msg.pose.pose.orientation
        rate = float(msg.twist.twist.angular.z)
        if not all(math.isfinite(value) for value in (pos.x, pos.y, q.x, q.y, q.z, q.w, rate)):
            return
        self.last_odom_time = time.monotonic()
        self.yaw_rate += 0.25 * (rate - self.yaw_rate)
        self.odom_x = float(pos.x)
        self.odom_y = float(pos.y)
        self.odom_yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)

        if self.prev_odom_xy is not None and self.drive_enabled:
            dx = self.odom_x - self.prev_odom_xy[0]
            dy = self.odom_y - self.prev_odom_xy[1]
            self.traveled_distance += math.hypot(dx, dy)
        self.prev_odom_xy = (self.odom_x, self.odom_y)

    def drive_enabled_callback(self, msg):
        self.drive_enabled = bool(msg.data)

    def tape_end_callback(self, msg):
        """Lock the last short stretch only after repeated views of matching endpoints."""
        if not self.get_parameter('finish_from_tape').value or self.finished:
            return
        now = time.monotonic()
        endpoint = float(msg.vector.x)
        if (not self.drive_enabled or self.finish_goal is not None
                or self.traveled_distance < self.get_parameter('track_finish_distance').value - 3.0
                or now - self.last_odom_time > 0.25
                or self.last_valid_lane_time is None or now - self.last_valid_lane_time > 0.25
                or abs(self.lane_head_err) > math.radians(12)
                or abs(self.lane_lat_err) > 0.09
                or msg.vector.z != 1.0 or not 0.15 <= endpoint <= 0.95):
            self.finish_samples.clear()
            return

        goal = self.traveled_distance + endpoint
        if self.finish_samples and (
            now - self.finish_samples[-1][0] > 0.2
            or abs(goal - self.finish_samples[-1][1]) > 0.09
        ):
            self.finish_samples.clear()
        self.finish_samples.append((now, goal))
        if len(self.finish_samples) > 7:
            self.finish_samples.pop(0)
        if len(self.finish_samples) < 4 or now - self.finish_samples[0][0] < 0.16:
            return

        self.confirmed_end = sorted(sample[1] for sample in self.finish_samples)[len(self.finish_samples) // 2]
        self.last_end_confirmation = now
        if endpoint <= 0.42:
            self.finish_goal = self.confirmed_end
            self.finish_heading = wrap_angle(self.odom_yaw + self.lane_head_err)
            self.finish_started = now
            self.get_logger().info(f'Tape end confirmed, {endpoint:.2f} m ahead of the axle.')

    def _finish_run(self, reason):
        self.finished = True
        self._publish_cmd(0.0, 0.0)
        self.enable_pub.publish(Bool(data=False))
        self.get_logger().info(f'{reason} at {self.traveled_distance:.2f} m odometry.')

    def _finish_step(self, now):
        remaining = self.finish_goal - self.traveled_distance
        if remaining <= 0.035:
            self._finish_run('Tape end reached')
            return
        if (now - self.finish_started > 6.0 or now - self.last_odom_time > 0.25
                or self.last_lane_msg_time is None or now - self.last_lane_msg_time > 0.25):
            self._finish_run('Final approach stopped on timeout or stale data')
            return
        yaw_error = wrap_angle(self.finish_heading - self.odom_yaw)
        if abs(yaw_error) > math.radians(12):
            self._finish_run('Final approach stopped on heading error')
            return
        progress = Vector3Stamped()
        progress.header.stamp = self.get_clock().now().to_msg()
        progress.vector.x = remaining
        progress.vector.z = 1.0
        self.finish_pub.publish(progress)
        omega = max(-0.16, min(0.16, 1.0 * yaw_error - 0.20 * self.yaw_rate))
        self._publish_cmd(min(0.10, max(0.08, remaining)), omega)

    def lane_error_callback(self, msg):
        """Receive metric lateral (m) and heading (rad) lane errors."""
        now = time.monotonic()
        self.last_lane_msg_time = now
        lat = float(msg.vector.x)
        head = float(msg.vector.y)
        self.visible_lines = int(round(msg.vector.z)) if math.isfinite(msg.vector.z) else 0
        if self.visible_lines < 2 or not (math.isfinite(lat) and math.isfinite(head)):
            self.visible_lines = 0
            return
        if self.last_valid_lane_time is not None and now - self.last_valid_lane_time <= 0.6:
            alpha = 0.45
            self.lane_lat_err += alpha * (lat - self.lane_lat_err)
            self.lane_head_err = wrap_angle(self.lane_head_err + alpha * wrap_angle(head - self.lane_head_err))
        else:
            self.lane_lat_err = lat
            self.lane_head_err = head
        self.last_valid_lane_time = now

    def obstacle_callback(self, msg):
        """Monitor ToF forward corridor clearance and trigger lane changes."""
        self.latest_clearance = float(msg.data)
        if self.finished or self.lane_change_active:
            return

        trigger = self.get_parameter('obstacle_trigger_distance').value
        if self.latest_clearance >= trigger:
            return

        if self.obstacle_stage == 0:
            if self._start_lane_change('left'):
                self.obstacle_stage = 1
                self.left_lane_armed = False
                self.aligned_since = None
                self.get_logger().info(
                    f'Obstacle at {self.latest_clearance:.2f} m: switching to left lane.'
                )
        elif self.obstacle_stage == 1 and self.left_lane_armed:
            if self._start_lane_change('right'):
                self.obstacle_stage = 2
                self.get_logger().info(
                    f'Second obstacle at {self.latest_clearance:.2f} m: '
                    'switching back to right lane.'
                )

    def _start_lane_change(self, new_lane):
        """Capture local path origin in fused odom frame and begin smooth lane change."""
        if self.odom_x is None or self.odom_y is None or self.odom_yaw is None:
            return False
        shift_dist = self.get_parameter('lane_shift_distance').value
        self.target_lane = new_lane
        self._publish_target_lane()
        self.lane_change_active = True
        self.lc_start_x = self.odom_x
        self.lc_start_y = self.odom_y
        self.lc_start_yaw = self.odom_yaw
        self.lc_shift = shift_dist if new_lane == 'left' else -shift_dist
        return True

    def _update_left_lane_arming(self):
        """Arm second obstacle detection only after clearing first obstacle and stabilizing."""
        aligned = abs(self.lane_lat_err) <= self.get_parameter('alignment_tolerance_m').value
        cleared = self.latest_clearance >= self.get_parameter('obstacle_clear_distance').value
        if self.visible_lines < 2 or not aligned or not cleared:
            self.aligned_since = None
            return

        now = time.monotonic()
        if self.aligned_since is None:
            self.aligned_since = now
        elif now - self.aligned_since >= self.get_parameter('alignment_time').value:
            if not self.left_lane_armed:
                self.left_lane_armed = True
                self.get_logger().info(
                    'Stabilized in left lane and cleared first obstacle; '
                    'armed for second obstacle.'
                )

    def _run_lane_change_step(self):
        """Track local smoothstep trajectory, handing back to camera smoothly at end."""
        if self.odom_x is None or self.odom_y is None or self.odom_yaw is None:
            self._publish_cmd(0.0, 0.0)
            return

        dx = self.odom_x - self.lc_start_x
        dy = self.odom_y - self.lc_start_y
        cos_y = math.cos(self.lc_start_yaw)
        sin_y = math.sin(self.lc_start_yaw)
        local_x = dx * cos_y + dy * sin_y
        local_y = -dx * sin_y + dy * cos_y
        local_yaw = wrap_angle(self.odom_yaw - self.lc_start_yaw)

        length = self.get_parameter('lane_change_length').value
        u = local_x / length
        y_ref, dy_du, d2y_du2 = smoothstep_lane_change(u, self.lc_shift)
        slope = dy_du / length
        desired_yaw = math.atan(slope)

        v_cmd = self.get_parameter('linear_speed').value * 0.85
        d2y_dx2 = d2y_du2 / (length * length)
        yaw_rate_ff = (d2y_dx2 / (1.0 + slope * slope)) * v_cmd

        lat_err = y_ref - local_y
        yaw_err = wrap_angle(desired_yaw - local_yaw)
        omega = (
            yaw_rate_ff
            + self.get_parameter('lane_change_yaw_gain').value * yaw_err
            + self.get_parameter('lane_change_lateral_gain').value * lat_err
        )
        max_w = self.get_parameter('max_angular_speed').value
        omega = max(-max_w, min(max_w, omega))

        camera_locked = (
            u >= 0.70
            and self.visible_lines >= 2
            and abs(self.lane_lat_err) <= 0.14
        )
        if camera_locked or u >= 1.05:
            self.lane_change_active = False
            self.get_logger().info(
                f'Completed shift into {self.target_lane} lane (u={u:.2f}).'
            )
            return

        self._publish_cmd(v_cmd, omega)

    def control_loop(self):
        """Fixed-rate 30 Hz control loop."""
        if self.finished:
            self._publish_cmd(0.0, 0.0)
            return
        if not self.drive_enabled:
            self._publish_cmd(0.0, 0.0)
            return
        if self.traveled_distance >= self.get_parameter('track_finish_distance').value:
            self._finish_run('Distance limit reached')
            return

        now = time.monotonic()
        if self.finish_goal is not None:
            self._finish_step(now)
            return
        if (
            self.last_lane_msg_time is None
            or (now - self.last_lane_msg_time) > self.get_parameter('sensor_timeout_sec').value
        ):
            self._publish_cmd(0.0, 0.0)
            return

        if self.lane_change_active:
            self._run_lane_change_step()
            return

        if self.visible_lines < 2:
            if (
                self.last_valid_lane_time is not None
                and (now - self.last_valid_lane_time)
                <= self.get_parameter('brief_loss_grace_sec').value
                and self.traveled_distance < self.get_parameter('track_finish_distance').value
            ):
                k_lat = self.get_parameter('lateral_gain').value
                k_head = self.get_parameter('heading_gain').value
                max_w = self.get_parameter('max_angular_speed').value
                omega = max(-max_w, min(max_w, k_lat * self.lane_lat_err + k_head * self.lane_head_err))
                self._publish_cmd(min(0.10, self.get_parameter('min_linear_speed').value), omega)
                return

            if now - self.last_status_log >= 2.0:
                self.get_logger().warning('Lane markings lost; holding position.')
                self.last_status_log = now
            self._publish_cmd(0.0, 0.0)
            return

        if self.obstacle_stage == 1:
            self._update_left_lane_arming()

        k_lat = self.get_parameter('lateral_gain').value
        k_head = self.get_parameter('heading_gain').value
        max_w = self.get_parameter('max_angular_speed').value
        damping = self.get_parameter('yaw_rate_damping').value
        omega = k_lat * self.lane_lat_err + k_head * self.lane_head_err - damping * self.yaw_rate
        omega = max(-max_w, min(max_w, omega))

        v_max = self.get_parameter('linear_speed').value
        v_min = self.get_parameter('min_linear_speed').value
        slowdown = min(1.0, max(abs(self.lane_lat_err) / 0.15, abs(omega) / max_w))
        v_cmd = v_max - (v_max - v_min) * slowdown
        if self.confirmed_end is not None and now - self.last_end_confirmation < 0.4:
            remaining = self.confirmed_end - self.traveled_distance
            v_cmd = min(v_cmd, max(0.10, min(v_max, 0.20 * remaining)))

        if now - self.last_status_log >= 2.0:
            self.get_logger().info(
                f'Following {self.target_lane} lane: '
                f'y_err={self.lane_lat_err:+.3f}m, dist={self.traveled_distance:.2f}m'
            )
            self.last_status_log = now

        self._publish_cmd(v_cmd, omega)

    def _publish_cmd(self, linear, angular):
        now = time.monotonic()
        dt = min(0.1, now - self.last_output_time)
        self.last_output_time = now
        if linear > 0.0:
            dv = self.get_parameter('linear_acceleration').value * dt
            dw = self.get_parameter('angular_acceleration').value * dt
            if dv > 0.0:
                linear = min(linear, self.last_linear + dv)
            if dw > 0.0:
                angular = max(self.last_angular - dw, min(angular, self.last_angular + dw))
        self.last_linear, self.last_angular = linear, angular
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'base_link'
        cmd.twist.linear.x = float(linear)
        cmd.twist.angular.z = float(angular)
        self.cmd_pub.publish(cmd)


def main(args=None):
    """Entry point for motion controller node."""
    rclpy.init(args=args)
    node = MotionControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_cmd(0.0, 0.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
