"""Place the lane centre line in the robot's IMU + encoder frame.

Every camera frame is matched with where the robot was WHEN THE PICTURE WAS TAKEN,
so camera delay does not reach the steering. The state is the line y = c + theta * x
plus the small yaw error of the camera mount. Without tape the line simply stays put.
"""
from bisect import bisect_left
from collections import deque
import math

import numpy as np

LOOKAHEAD = 0.75      # m, measured from the camera
CAMERA_AHEAD = 0.35   # m from the wheel axle to the camera, measured from recorded runs. Wrong = zigzag.
LATERAL_NOISE, HEADING_NOISE = 0.05, 0.12  # m, rad per frame
START_HOLD, HOLD = 0.3, 0.8  # s: frames just before the tape disappears are unreliable, so wait before using any
FAST_HOLD = 0.15  # s: when fast, the line follows the camera much sooner
END_AHEAD = 0.7  # m: where the tape ends, measured from the last place it was seen


class LaneFusion:
    def __init__(self, target=10.0, after_end=0.0, longest=11.5, camera_yaw=0.01):
        self.target, self.after_end, self.longest = target, after_end, longest
        self.camera_yaw = camera_yaw
        self.fast = True  # False: trust IMU + encoders more than the camera
        self.lane_width = None  # Task 2: distance between the lane centres
        self.poses = deque(maxlen=400)
        self.reset()

    def reset(self):
        self.poses.clear()
        self.s = np.array([0.0, 0.0, self.camera_yaw])
        self.P = np.diag([0.3, 0.2, 0.015]) ** 2
        self.frames = 0
        self.rejected = []
        self.last_seen = None
        self.strong_until = 0.0
        self.frame_at = 0.0
        self.strong_run = 0
        self.last_x = 0.0
        self.last_t = None
        self.end = None
        self.end_samples = deque(maxlen=12)
        self.pending = deque()
        self.misses = 0
        self.last_strong = None
        self.lane = 0
        self.new_lane_frames = 99

    def add_pose(self, t, x, y, yaw):
        if self.poses and t <= self.poses[-1][0]:
            t = self.poses[-1][0] + 1e-4
        self.poses.append((t, x, y, yaw))

    def pose_at(self, t):
        """Interpolated pose, or None when the time is outside the history."""
        if len(self.poses) < 2 or t < self.poses[0][0] or t > self.poses[-1][0] + 0.06:
            return None
        i = min(max(bisect_left(self.poses, (t,)), 1), len(self.poses) - 1)
        a, b = self.poses[i - 1], self.poses[i]
        k = min(1.0, max(0.0, (t - a[0]) / (b[0] - a[0])))
        return tuple(a[j] + k * (b[j] - a[j]) for j in (1, 2, 3))

    def add_frame(self, t, valid, lateral=0.0, heading=0.0, strong=True):
        """Take every camera frame. Return True when an older frame was used."""
        pose = self.pose_at(t)
        if pose is not None:
            self.frame_at = self.along(pose[0], pose[1])
        if not (valid and strong):
            self.strong_run = 0
        if not valid:
            self.misses += 1
            if self.misses >= 4:
                self.pending.clear()
            return False
        # Short tape gives a guessed answer. Skip it unless it is all we had for a while.
        if strong:
            self.last_strong = t
            self.strong_run += 1
            # One lucky picture does not prove that the tape goes on.
            if pose is not None and self.strong_run >= 5:
                self.strong_until = self.frame_at
        elif self.frames >= 15 and self.last_strong is not None and t - self.last_strong < 3.0:
            self.misses += 1
            if self.misses >= 3:
                self.pending.clear()
            return False
        self.misses = 0
        self.pending.append((t, lateral, heading))
        used = False
        # Correct quickly at the start; later the line is known, so be careful.
        hold = FAST_HOLD if self.fast else START_HOLD if self.last_x < 1.5 or self.new_lane_frames < 30 else HOLD
        while self.pending and t - self.pending[0][0] >= hold:
            used = self.add_lane(*self.pending.popleft()) or used
        return used

    def add_lane(self, t, lateral, heading):
        """Return True when the tape measurement agrees with the known line."""
        pose = self.pose_at(t)
        if pose is None or not (math.isfinite(lateral) and math.isfinite(heading)):
            return False
        x, y, yaw = pose
        beside = 0.0
        if self.lane_width:
            # Use pictures taken while driving along a lane, not while crossing between lanes.
            side = self.offset(x, y)
            lane = 1 if side > self.lane_width / 2 else 0
            beside = lane * self.lane_width
            if self.frames >= 15 and (abs(side - beside) > 0.15 or abs(yaw - self.s[1]) > 0.17):
                return False
            if lane != self.lane:
                # The real distance between the lanes is only roughly known: let the camera set it.
                self.lane, self.new_lane_frames, self.rejected = lane, 0, []
                self.P[0, 0] += 0.10 ** 2
        if self.last_t is not None:
            dt, dx = max(0.0, t - self.last_t), abs(x - self.last_x)
            # Allow for gyro drift, encoder error and a lane that is not perfectly straight.
            # Larger values follow the camera faster while driving.
            side_drift, turn_drift = (0.02, 0.02) if self.fast else (0.008, 0.006)
            self.P += np.diag([(0.002 ** 2) * dt + (side_drift ** 2) * dx,
                               (0.0008 ** 2) * dt + (turn_drift ** 2) * dx, 0.0])
        self.last_t, self.last_x = t, x
        # Undo the robot's own pose: line position LOOKAHEAD ahead, and line direction.
        relative = yaw
        # The pose is the wheel axle; the camera sits in front of it and swings sideways in every turn.
        reach = CAMERA_AHEAD + LOOKAHEAD
        z = np.array([y - beside + lateral * math.cos(relative) + reach * math.sin(relative), heading + yaw])
        ahead = x + reach * math.cos(relative) - lateral * math.sin(relative)
        H = np.array([[1.0, ahead, LOOKAHEAD], [0.0, 1.0, 1.0]])
        # Neighbouring frames share the same error, so no single stretch may turn the line.
        R = np.diag([LATERAL_NOISE, HEADING_NOISE]) ** 2
        innovation = z - H @ self.s
        S = H @ self.P @ H.T + R
        settled = self.frames >= 15
        if abs(innovation[0]) > (((0.10 if self.fast else 0.05) if self.new_lane_frames >= 15 else 0.20) if settled else 0.35) or abs(innovation[1]) > (0.08 if settled else 0.35):
            # A steady, nearby, parallel answer over a long stretch means OUR line is off.
            self.rejected = [v for v in self.rejected if x - v[0] < 1.0] + [(x, *innovation)]
            seen = np.array(self.rejected)
            if (len(seen) >= 30 and np.ptp(seen[:, 0]) > 0.7 and np.ptp(seen[:, 1]) < 0.04
                    and abs(seen[:, 1].mean()) < 0.12 and np.abs(seen[:, 2]).max() < 0.08):
                self.s = self.s + np.array([0.3 * seen[:, 1].mean(), 0.0, 0.0])
                self.rejected = []
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ innovation
        A = np.eye(3) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T
        self.frames += 1
        self.new_lane_frames += 1
        self.rejected = []
        self.last_seen = t
        # Tape seen after its supposed end: it was only a gap.
        if self.end is not None and self.along(x, y) > self.end + 0.05:
            self.end = None
            self.end_samples.clear()
        return True

    def along(self, x, y):
        c, theta, _ = self.s
        return x * math.cos(theta) + (y - c) * math.sin(theta)

    def offset(self, x, y):
        """Distance from the centre line, + means the robot is to the left."""
        c, theta, _ = self.s
        return (y - c) * math.cos(theta) - x * math.sin(theta)

    def add_end(self, t, distance):
        """Lock the tape end after several matching views."""
        pose = self.pose_at(t)
        if pose is None or not 0.15 <= distance <= 1.2:
            return
        self.end_samples.append((t, self.along(pose[0], pose[1]) + CAMERA_AHEAD + distance))
        recent = [d for stamp, d in self.end_samples if t - stamp < 0.8]
        if len(recent) >= 6 and max(recent) - min(recent) < 0.12:
            self.end = sorted(recent)[len(recent) // 2]

    @property
    def goal(self):
        """Stop at the target. With after_end set, continue that far past the tape end instead."""
        if self.after_end <= 0:
            return self.target
        end = self.end
        if end is None and self.poses and self.frames:
            # Not seen for a while, measured where the pictures were taken: the tape has ended.
            if self.frame_at - self.strong_until > 0.35:
                end = self.strong_until + CAMERA_AHEAD + END_AHEAD
        if end is None:
            return self.target
        return min(self.longest, max(self.target, end + self.after_end))
