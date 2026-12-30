#!/usr/bin/env python3
"""Task 2: start in the right lane and change lane for every obstacle the ultrasonic sensor sees.

The ESP32 decides and steers the lane change itself (see lane_core.h), so Wi-Fi or camera
delay cannot make it late. This program finds the lane lines with the camera, tells the
detector which lane to look for, and keeps the centre of the lane being driven exact.
"""
import math
import sys

from geometry_msgs.msg import Vector3Stamped
from lane_fusion import CAMERA_AHEAD, LOOKAHEAD
import task1_final
from task1_final import READY, RUNNING, FinalRun, clock, say

LANE_WIDTH = 0.435  # m between the two lane centres, until the camera has measured it
OBSTACLE_AT = 2.0   # m: distance that starts a lane change
NAMES = ('RIGHT', 'LEFT')


class TwoLaneRun(FinalRun):
    def __init__(self, *args):
        super().__init__(*args)
        self.fusion.lane_width = LANE_WIDTH
        self.range, self.lane, self.changing = -2.0, 0, False

    def on_telemetry(self, item, now):
        if len(item) >= 12:
            self.range, lane, self.changing = float(item[9]), int(item[10]), item[11] == '1'
            if lane != self.lane:
                say(f'  >>> Obstacle at {self.range:.2f} m: moving to the {NAMES[lane]} lane')
            self.lane = lane
        super().on_telemetry(item, now)
        self.write('range', f'{now:.3f}', self.range, self.lane, int(self.changing))
        if self.state in (READY, RUNNING) and self.fusion.frames >= 15:
            self.publish_hint()

    def publish_hint(self):
        """Where the wanted lane should appear in the picture right now."""
        relative = self.fusion.s[1] - self.pose[2] + self.fusion.s[2]
        hint = Vector3Stamped()
        hint.header.stamp = self.get_clock().now().to_msg()
        hint.vector.x = float(-self.from_centre() / math.cos(relative) + LOOKAHEAD * math.tan(relative)
                              + CAMERA_AHEAD * math.tan(self.fusion.s[1] - self.pose[2]))
        hint.vector.y = float(relative)
        hint.vector.z = float(1 + self.lane)
        self.hint_pub.publish(hint)

    def from_centre(self):
        return self.fusion.offset(*self.pose[:2]) - self.lane * self.fusion.lane_width

    def calibrate(self):
        problem = super().calibrate()
        if problem:
            return problem
        if self.widths:
            self.fusion.lane_width = round(self.lane_width(), 3)
        self.events.clear()
        self.link.send(f'M,{self.fusion.lane_width},{OBSTACLE_AT}')
        if self.wait_event(['TASK2_ON'], 1.0) is None:
            return 'The ESP32 did not accept Task 2. Upload the new code.'
        self.poll(0.5)
        if self.range < -1.5:
            return 'The ultrasonic sensor does not answer. Check its wires (TRIG 4, ECHO 34, 5V, GND).'
        say(f'  Ultrasonic works: {self.describe_range()}')
        if 0 < self.range < OBSTACLE_AT + 0.3:
            return 'Something is too close in front of the robot. Clear the first 2.5 m.'
        return None

    def describe_range(self):
        return f'{self.range:.2f} m to the nearest object' if self.range > 0 else 'nothing in front'

    def after_check(self):
        """Let the user try the sensor by hand. The motors stay off."""
        say('  Now put a box in front of the robot. Live distance for 20 s:')
        for _ in range(20):
            self.poll(1.0)
            say(f'    {self.describe_range()}{"   <-- would change lane" if 0 < self.range <= OBSTACLE_AT else ""}')

    def progress(self):
        seen = self.fusion.last_strong is not None and clock() - self.fusion.last_strong < 1.0
        lane = f'to {NAMES[self.lane]}' if self.changing else NAMES[self.lane]
        return (f'  {self.fusion.along(*self.pose[:2]):5.2f} m   {lane:8s} from centre {100 * self.from_centre():+.1f} cm'
                f'   obstacle {f"{self.range:.2f} m" if self.range > 0 else "--"}   {self.speed:.2f} m/s   '
                f'{"camera + IMU" if seen and not self.changing else "IMU + encoders"}')


if __name__ == '__main__':
    sys.exit(task1_final.main(TwoLaneRun))
