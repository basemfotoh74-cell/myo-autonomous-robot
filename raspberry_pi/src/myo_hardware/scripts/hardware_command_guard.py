#!/usr/bin/env python3
"""Forward requested motion only while physical perception and odometry are fresh."""
import math
import time

from geometry_msgs.msg import TwistStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Range
import rclpy
from rclpy.node import Node


class CommandGuard(Node):
    def __init__(self):
        super().__init__('hardware_command_guard')
        self.declare_parameter('require_range', False)
        self.declare_parameter('timeout_sec', 0.5)
        self.declare_parameter('lane_loss_grace_sec', 0.0)
        self.declare_parameter('allow_tape_finish', False)
        self.declare_parameter('lane_topic', '/perception/lane_error_relative')
        self.last_command = None
        self.command_time = 0.0
        self.odom_time = 0.0
        self.lane_time = 0.0
        self.range_time = 0.0
        self.lane_valid = False
        self.last_valid_lane_time = float('-inf')
        self.last_near_end_time = float('-inf')
        self.finish_request_time = float('-inf')
        self.pub = self.create_publisher(TwistStamped, '/diff_drive_base_controller/cmd_vel', 1)
        self.create_subscription(TwistStamped, '/hardware/cmd_vel_request', self.command_callback, 1)
        self.create_subscription(Odometry, '/odometry/filtered', self.odom_callback, 1)
        self.create_subscription(Vector3Stamped, self.get_parameter('lane_topic').value, self.lane_callback, 1)
        self.create_subscription(Range, '/tof/range', self.range_callback, 1)
        self.create_subscription(Vector3Stamped, '/perception/tape_end', self.tape_end_callback, 1)
        self.create_subscription(Vector3Stamped, '/hardware/finish_approach', self.finish_callback, 1)
        self.create_timer(0.05, self.tick)

    def command_callback(self, msg):
        if math.isfinite(msg.twist.linear.x) and math.isfinite(msg.twist.angular.z):
            self.last_command = msg
            self.command_time = time.monotonic()

    def odom_callback(self, msg):
        if all(math.isfinite(v) for v in (msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.orientation.w)):
            self.odom_time = time.monotonic()

    def lane_callback(self, msg):
        self.lane_valid = msg.vector.z >= 2 and math.isfinite(msg.vector.x) and math.isfinite(msg.vector.y)
        self.lane_time = time.monotonic()
        if self.lane_valid:
            self.last_valid_lane_time = self.lane_time

    def range_callback(self, msg):
        if math.isfinite(msg.range) and msg.min_range <= msg.range <= msg.max_range:
            self.range_time = time.monotonic()

    def tape_end_callback(self, msg):
        if msg.vector.z == 1.0 and 0.15 <= msg.vector.x <= 0.45:
            self.last_near_end_time = time.monotonic()

    def finish_callback(self, msg):
        if msg.vector.z == 1.0 and 0.0 < msg.vector.x <= 0.45:
            self.finish_request_time = time.monotonic()
        else:
            self.finish_request_time = float('-inf')

    def tick(self):
        now = time.monotonic()
        timeout = self.get_parameter('timeout_sec').value
        fresh = all(now - stamp < timeout for stamp in (self.command_time, self.odom_time, self.lane_time))
        if self.get_parameter('require_range').value:
            fresh = fresh and now - self.range_time < timeout
        output = TwistStamped()
        output.header.stamp = self.get_clock().now().to_msg()
        output.header.frame_id = 'base_link'
        grace = self.get_parameter('lane_loss_grace_sec').value
        lane_ok = (now - self.last_valid_lane_time <= grace) if grace > 0 else self.lane_valid
        if fresh and self.last_command is not None:
            v = self.last_command.twist.linear.x
            w = self.last_command.twist.angular.z
            finishing = (self.get_parameter('allow_tape_finish').value
                         and now - self.last_near_end_time < 6.0
                         and now - self.finish_request_time < 0.25
                         and 0.0 <= v <= 0.105 and abs(w) <= 0.16)
            if lane_ok or finishing:
                output.twist = self.last_command.twist
        self.pub.publish(output)


def main():
    rclpy.init()
    node = CommandGuard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
