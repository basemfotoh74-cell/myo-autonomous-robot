#!/usr/bin/env python3
"""Check Task 1 is ready, arm the motors after GO, and always disarm on exit."""
import math
import select
import sys
import time

from geometry_msgs.msg import TwistStamped, Vector3Stamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool


class Task1Go(Node):
    def __init__(self):
        super().__init__('task1_go')
        self.lane = []
        self.odom = []
        self.enabled = False
        self.speed = 0.0
        self.requested = 0.0
        self.stalled = 0.0
        self.last_odom = time.monotonic()
        self.enable = self.create_publisher(Bool, '/hardware/enable_motors', 1)
        self.create_subscription(Vector3Stamped, '/perception/lane_error_relative', self.on_lane, 5)
        self.create_subscription(Odometry, '/diff_drive_base_controller/odom', self.on_odom, 5)
        self.create_subscription(TwistStamped, '/diff_drive_base_controller/cmd_vel', self.on_command, 1)
        self.create_subscription(Bool, '/hardware/drive_enabled', self.on_enabled, 1)

    def on_lane(self, msg):
        age = self.get_clock().now().nanoseconds * 1e-9 - (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        self.lane.append((msg.vector.x, msg.vector.y, msg.vector.z, age))

    def on_odom(self, msg):
        self.odom.append(msg.pose.pose.position.x)
        self.speed = msg.twist.twist.linear.x
        now = time.monotonic()
        # Add up only time covered by fresh wheel readings, never message gaps.
        elapsed = min(0.2, now - self.last_odom)
        self.last_odom = now
        if abs(self.speed) > 0.02 or self.requested < 0.05:
            self.stalled = 0.0
        else:
            self.stalled += elapsed

    def on_command(self, msg):
        self.requested = msg.twist.linear.x

    def on_enabled(self, msg):
        self.enabled = bool(msg.data)

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def problems(self):
        """Return a list of reasons not to drive."""
        found = []
        if self.enable.get_subscription_count() < 1:
            found.append('ESP32 is NOT connected: start run_micro_ros_agent.sh, then press EN on the ESP32.')
        if len(self.odom) < 20:
            found.append(f'Encoder odometry missing or slow ({len(self.odom)} messages in 3 s).')
        if self.count_publishers('/hardware/cmd_vel_request') < 1:
            found.append('Controller is not running: start run_hardware.sh task1 true.')
        valid = [item for item in self.lane if item[2] >= 2]
        if not self.lane:
            found.append('No lane messages: the camera or lane detector is not running.')
        elif len(valid) < 0.8 * len(self.lane):
            found.append(f'Lane valid in only {len(valid)}/{len(self.lane)} frames. '
                         'Clear the lane, or press "Set current position as center" again.')
        else:
            lateral = sorted(item[0] for item in valid)[len(valid) // 2]
            heading = math.degrees(sorted(item[1] for item in valid)[len(valid) // 2])
            age = sorted(item[3] for item in valid)[len(valid) // 2]
            print(f'Lane: {100 * lateral:+.1f} cm, {heading:+.1f} deg, camera delay {age:.2f} s, '
                  f'{len(self.lane) / 3:.0f} Hz')
            if abs(lateral) > 0.08 or abs(heading) > 10:
                found.append('Place the robot closer to the lane center, facing straight.')
            if age > 0.9:
                found.append('Camera delay is too long for safe steering.')
        return found


def main():
    rclpy.init()
    node = Task1Go()
    try:
        print('Checking for a few seconds; keep the robot still...')
        node.spin_for(2.0)
        node.lane.clear()
        node.odom.clear()
        node.spin_for(3.0)
        found = node.problems()
        if found:
            print('NOT READY:')
            for item in found:
                print(' -', item)
            return
        if input('READY. Type GO to drive: ').strip() != 'GO':
            print('Cancelled.')
            return
        for _ in range(30):
            node.enable.publish(Bool(data=True))
            node.spin_for(0.1)
            if node.enabled:
                break
        if not node.enabled:
            print('The ESP32 did not confirm. Motors not started.')
            return
        print('RUNNING. Press ENTER to STOP.')
        node.stalled = 0.0
        while node.enabled:
            node.spin_for(0.1)
            if node.stalled > 4.0:
                # Do not leave stalled motors at full power, or let them jump on reconnect.
                print('STOPPED: driving was requested for 4 s but both wheels are still. '
                      'Check the motor battery, driver and wires.')
                break
            if select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                break
        print('Stopped.')
    except (KeyboardInterrupt, EOFError):
        print('Stopped.')
    finally:
        for _ in range(10):
            if not rclpy.ok():
                break
            node.enable.publish(Bool(data=False))
            node.spin_for(0.03)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
