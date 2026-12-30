#!/usr/bin/env python3
"""Task 1 final run: calibrate, find the lane centre, then drive with camera + IMU + encoders."""
import argparse
from collections import deque
import fcntl
import math
import os
from pathlib import Path
import select
import signal
import struct
import sys
import termios
import time

from geometry_msgs.msg import Vector3Stamped
from lane_fusion import CAMERA_AHEAD, LOOKAHEAD, LaneFusion
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node

PICTURE_AGE = 0.05  # s from taking a picture to receiving its lane position
IDLE, CALIBRATING, READY, RUNNING, DONE, FAULT = range(6)


CLOCK_START = time.time() - time.monotonic()


def clock():
    """Steady time. The Pi sets its clock from the internet, which must not shift camera against IMU."""
    return CLOCK_START + time.monotonic()


def say(*values, **options):
    """Print, but never let a lost Wi-Fi terminal stop the run."""
    try:
        print(*values, **{'flush': True, **options})
    except OSError:
        pass


class Link:
    """Checked text messages over the ESP32 USB cable."""

    def __init__(self, port):
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        mode = termios.tcgetattr(self.fd)
        mode[0] = mode[1] = mode[3] = 0
        mode[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        mode[4] = mode[5] = termios.B115200
        termios.tcsetattr(self.fd, termios.TCSANOW, mode)
        self.buffer = b''

    def reset(self):
        """Same as pressing EN. The ESP32 always starts with the motors off."""
        dtr, rts = (struct.pack('I', bit) for bit in (termios.TIOCM_DTR, termios.TIOCM_RTS))
        try:
            fcntl.ioctl(self.fd, termios.TIOCMBIC, dtr)
            fcntl.ioctl(self.fd, termios.TIOCMBIS, rts)
            time.sleep(0.15)
            fcntl.ioctl(self.fd, termios.TIOCMBIC, rts)
        except OSError:
            pass
        self.buffer = b''

    def send(self, body):
        total = 0
        for value in body.encode():
            total ^= value
        try:
            os.write(self.fd, f'${body}*{total:02X}\n'.encode())
        except OSError:
            pass

    def read(self):
        """Return the valid messages received since the last call."""
        while True:
            try:
                data = os.read(self.fd, 4096)
            except OSError:
                break
            if not data:
                break
            self.buffer += data
        *lines, self.buffer = self.buffer.split(b'\n')
        self.buffer = self.buffer[-300:]
        found = []
        for line in lines:
            body, star, check = line[line.rfind(b'$') + 1:].strip().partition(b'*')
            total = 0
            for value in body:
                total ^= value
            try:
                if star and total == int(check, 16):
                    found.append(body.decode().split(','))
            except ValueError:
                pass
        return found


class FinalRun(Node):
    def __init__(self, port, target, log):
        super().__init__('task1_final')
        self.link = Link(port)
        self.fusion = LaneFusion(target=target)
        self.state = None
        self.pose = None
        self.pose_time = 0.0
        self.speed = 0.0
        self.pwm = (0, 0)
        self.changing = False
        self.clock_offset = None
        self.events = []
        self.lanes = []
        self.lags = deque(maxlen=60)
        self.widths = deque(maxlen=40)  # m: distance between the tapes, measured by the camera
        self.send_line = False
        self.last_line = 0.0
        self.log = open(log, 'w', buffering=1) if log else None
        self.odom_pub = self.create_publisher(Odometry, '/diff_drive_base_controller/odom', 5)
        self.hint_pub = self.create_publisher(Vector3Stamped, '/perception/lane_hint', 1)
        self.create_subscription(Vector3Stamped, '/perception/lane_error', self.on_lane, 5)
        self.create_subscription(Vector3Stamped, '/perception/tape_end', self.on_end, 5)

    def write(self, *values):
        if self.log:
            self.log.write(','.join(str(v) for v in values) + '\n')

    def stamp(self, msg):
        """Time the picture was taken. The camera driver's clock is wrong by up to a second,
        so use when pictures arrive: the quickest recent one had almost no waiting."""
        written = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.lags.append(clock() - written)
        return written + min(self.lags) - PICTURE_AGE

    def on_lane(self, msg):
        t, valid = self.stamp(msg), msg.vector.z >= 2
        raw = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        used = self.pose is not None and self.fusion.add_frame(
            t, valid, msg.vector.x, msg.vector.y, msg.vector.z > 2.2)
        self.lanes.append((clock(), valid, msg.vector.x, msg.vector.y, clock() - t))
        del self.lanes[:-200]
        self.write('lane', f'{t:.3f}', msg.vector.z, int(bool(used)), f'{msg.vector.x:.4f}', f'{msg.vector.y:.4f}',
                   *(f'{v:.5f}' for v in self.fusion.s), f'{clock() - raw:.3f}')

    def on_end(self, msg):
        if msg.vector.y > 0.3:
            self.widths.append(msg.vector.y)
        if msg.vector.z == 1.0 and self.state == RUNNING:
            before = self.fusion.end
            self.fusion.add_end(self.stamp(msg), msg.vector.x)
            if before is None and self.fusion.end is not None:
                say(f'  Tape end seen at {self.fusion.end:.2f} m. Will stop at {self.fusion.goal:.2f} m.')

    def record(self, on):
        """Ask the live view to save pictures of this run, for checking it afterwards."""
        try:
            if on:
                Path('/myo_reference/.recording').write_text(time.strftime('frames_%H%M%S'))
            else:
                Path('/myo_reference/.recording').unlink(missing_ok=True)
        except OSError:
            pass

    def poll(self, seconds=0.0):
        """Handle camera and ESP32 messages, and keep the ESP32 line up to date."""
        end = time.monotonic() + seconds
        while True:
            rclpy.spin_once(self, timeout_sec=0.004)
            now = clock()
            for item in self.link.read():
                if item[0] == 'E':
                    self.events.append(item[1])
                    self.write('event', f'{now:.3f}', item[1])
                elif item[0] == 'T' and len(item) >= 9:
                    self.on_telemetry(item, now)
            if self.send_line and now - self.last_line >= 0.04:
                self.last_line = now
                c, theta, _ = self.fusion.s
                self.link.send(f'L,{c:.4f},{theta:.5f},{self.fusion.goal:.3f}')
            if time.monotonic() >= end:
                return

    def on_telemetry(self, item, now):
        clock = int(item[1]) / 1000.0
        offset = now - clock
        # The fastest message shows the true clock difference; slower ones waited in USB.
        self.clock_offset = offset if self.clock_offset is None or abs(offset - self.clock_offset) > 1.0 \
            else min(self.clock_offset + 2e-6, offset)
        self.state = int(item[2])
        x, y, yaw, self.speed = (float(v) for v in item[3:7])
        self.pwm = (int(item[7]), int(item[8]))
        self.pose, self.pose_time = (x, y, yaw), now
        self.fusion.add_pose(clock + self.clock_offset, x, y, yaw)
        self.write('pose', f'{clock + self.clock_offset:.3f}', self.state, *item[3:9],
                   f'{self.fusion.offset(x, y):.4f}', f'{self.fusion.goal:.2f}')
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id, msg.child_frame_id = 'odom', 'base_link'
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        msg.twist.twist.linear.x = self.speed
        self.odom_pub.publish(msg)

    def wait_event(self, names, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.poll(0.02)
            for name in names:
                if name in self.events:
                    return name
        return None

    def connect(self):
        for _ in range(3):
            self.events.clear()
            self.link.reset()
            if self.wait_event(['HELLO_LANE1'], 4.0):
                return True
        return False

    def calibrate(self):
        """Zero the IMU and encoders, then measure the lane while standing still."""
        self.send_line = False
        self.events.clear()
        self.state = None
        self.hint_pub.publish(Vector3Stamped())  # the camera measures lane width and tilt again
        self.link.send('C')
        answer = self.wait_event(['CALIBRATED', 'IMU_FAILED'], 12.0)
        if answer != 'CALIBRATED':
            return 'The IMU does not answer. Check its wires (SDA 13, SCL 14).'
        self.clock_offset = None
        self.fusion.reset()
        self.lanes.clear()
        self.widths.clear()
        self.poll(3.0)
        if self.pose is None or clock() - self.pose_time > 0.3 or self.state != READY:
            return 'The ESP32 stopped answering. Check its USB cable.'
        if abs(self.pose[2]) > math.radians(0.5) or abs(self.pose[0]) > 0.01:
            return 'The robot moved during calibration. Keep your hands off it.'
        if len(self.lanes) < 20:
            return f'The camera is too slow or off ({len(self.lanes)} frames in 3 s).'
        good = [lane for lane in self.lanes if lane[1]]
        if len(good) < 0.7 * len(self.lanes) or self.fusion.frames < 15:
            return f'Both tapes seen in only {len(good)} of {len(self.lanes)} frames. Clear the lane in front.'
        side, angle = 100 * self.fusion.offset(*self.pose[:2]), math.degrees(-self.fusion.s[1])
        delay = sorted(lane[4] for lane in good)[len(good) // 2]
        say(f'  Lane found: robot is {abs(side):.1f} cm {"LEFT" if side > 0 else "RIGHT"} of the centre, '
              f'angle {angle:+.1f} deg, camera {len(self.lanes) / 3:.0f} fps, delay {delay:.2f} s'
              + (f', lane {100 * self.lane_width():.0f} cm wide' if self.widths else ''))
        if abs(side) > 10 or abs(angle) > 10:
            return 'Place the robot closer to the middle, pointing along the lane.'
        if delay > 1.5:
            return f'Camera delay is too long ({delay:.1f} s).'
        self.send_line = True
        self.poll(0.3)
        return None

    def lane_width(self):
        return sorted(self.widths)[len(self.widths) // 2]

    def lane_in_view(self):
        """True when the camera still sees the calibrated lane, checked just before driving."""
        recent = [lane for lane in self.lanes if clock() - lane[0] < 1.5]
        good = [lane for lane in recent if lane[1]]
        if len(good) < 10 or len(good) < 0.7 * len(recent) or self.pose is None:
            return False
        middle = sorted(lane[2] for lane in good)[len(good) // 2]
        relative = self.fusion.s[1] + self.fusion.s[2] - self.pose[2]
        expected = -self.fusion.offset(*self.pose[:2]) + LOOKAHEAD * relative + CAMERA_AHEAD * (relative - self.fusion.s[2])
        return abs(middle - expected) < 0.06

    def from_centre(self):
        return self.fusion.offset(*self.pose[:2])

    def after_check(self):
        pass

    def progress(self):
        seen = self.fusion.last_strong is not None and clock() - self.fusion.last_strong < 1.0
        return (f'  {self.fusion.along(*self.pose[:2]):5.2f} m   from centre {100 * self.from_centre():+.1f} cm'
                f'   {self.speed:.2f} m/s   power {self.pwm[0]}/{self.pwm[1]}   '
                f'{f"lane {100 * self.lane_width():.0f} cm   " if self.widths else ""}'
                f'{"camera + IMU" if seen else "NO TAPE: IMU + encoders"}')

    def drive(self):
        started, next_print, asked_stop, terminal = time.monotonic(), 0.0, False, True
        errors = []
        while True:
            self.poll(0.01)
            now = time.monotonic()
            if self.state == RUNNING and not self.changing:
                errors.append((self.pose[0], self.from_centre()))
            if now >= next_print and self.pose:
                next_print = now + 1.0
                say(self.progress())
            if terminal:
                try:
                    if select.select([sys.stdin], [], [], 0)[0]:
                        # An empty read means the terminal is gone (Wi-Fi lost), not Enter.
                        if sys.stdin.readline():
                            asked_stop = True
                        else:
                            terminal = False
                except (OSError, ValueError):
                    terminal = False
            if asked_stop:
                self.link.send('S')
            if self.state in (DONE, FAULT):
                break
            if clock() - self.pose_time > 2.0:
                say('  ESP32 link lost. It is following the last line by itself. BOOT stops it.')
                self.pose_time = clock() + 5.0
            if now - started > 90:
                asked_stop = True
        self.poll(0.8)
        reason = next((e for e in reversed(self.events) if e not in ('RUNNING', 'CALIBRATED')), '?')
        say(f'{reason}: {self.fusion.along(*self.pose[:2]):.2f} m')
        late = [abs(e) for x, e in errors if x > 1.0]
        if late:
            say(f'Distance from centre after the first metre: average {100 * sum(late) / len(late):.1f} cm, '
                  f'largest {100 * max(late):.1f} cm (estimated by the robot)')


def main(run=FinalRun):
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='/dev/myo_esp32')
    parser.add_argument('--distance', type=float, default=10.0)
    parser.add_argument('--log', default='')
    parser.add_argument('--check', action='store_true', help='Calibrate only; never drive')
    args = parser.parse_args()
    if not 0.3 <= args.distance <= 10.0:
        parser.error('Distance must be 0.3 to 10 m.')
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    rclpy.init()
    node = run(args.port, args.distance, args.log)
    try:
        say('1/3 Connecting to the ESP32...')
        if not node.connect():
            say('NOT READY: the ESP32 does not answer. Replug its USB cable and run this again.')
            return 1
        say('2/3 Calibrating. DO NOT touch the robot...')
        problem = None
        for attempt in range(4):
            problem = node.calibrate()
            if problem is None:
                break
            say(f'  Try {attempt + 1}: {problem}')
            node.poll(1.0)
        if problem:
            say('NOT READY:', problem)
            return 1
        if args.check:
            node.after_check()
            say('CHECK PASSED. Not driving.')
            return 0
        say(f'3/3 READY for {args.distance:g} m. Type GO and press Enter: ', end='')
        while node.state == READY:
            node.poll(0.02)
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if line.strip().upper() != 'GO':
                    say('Cancelled.')
                    return 0
                if not node.lane_in_view():
                    say('NOT DRIVING: the camera lost the tapes or the robot was moved. Clear the lane and run this again.')
                    return 1
                for _ in range(10):
                    node.link.send('G')
                    node.poll(0.1)
                    if node.state != READY:
                        break
                break
        if node.state not in (RUNNING, DONE, FAULT):
            say('The ESP32 did not start. Run this again.')
            return 1
        node.record(True)
        say('RUNNING. Press Enter to stop.')
        node.drive()
        return 0
    except KeyboardInterrupt:
        say('Stopped.')
        return 1
    finally:
        node.record(False)
        for _ in range(5):
            node.link.send('S')
            time.sleep(0.02)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    sys.exit(main())
