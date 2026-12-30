"""Lane detector that measures the camera tilt from the two tapes in every picture.

The camera mount moves while driving. The tapes are parallel on the floor, so the point
where they meet in the picture gives the true tilt, and the floor view is corrected with it.
"""
import math

import cv2
import numpy as np
from perception_geometry import build_bev_warp_matrix, compute_bev_valid_mask
from physical_lane_geometry import detect_physical_lane, estimate_tape_end

X_MIN, X_MAX, Y_MAX, RES = 0.05, 1.35, 0.75, 0.005
LOW, HIGH = math.radians(-4.0), math.radians(10.0)
WIDTHS = (0.435, 0.39)  # m: lane widths to try; the real one is then measured from the pictures
MIN_FAR, MIN_LENGTH = 0.75, 0.25  # m: how far and how much of each tape must be seen


class TiltingLane:
    def __init__(self, camera_matrix, position, image_size, spacing, pitch, lookahead=0.75):
        self.k = np.asarray(camera_matrix, float)
        self.position = np.asarray(position, float)
        self.image_size = image_size
        self.spacing, self.lookahead = spacing, lookahead
        self.pitch = self.start_pitch = pitch
        self.views = {}
        self.center = self.heading = None
        self.missed = 0
        self.turn = 0
        self.seen = 0

    def restart(self):
        """Forget the old lane, so every run measures its own lane width and camera tilt."""
        self.center = self.heading = None
        self.spacing, self.pitch = WIDTHS[0], self.start_pitch
        self.missed = self.seen = 0

    def view(self, pitch):
        """Floor view matrices for a tilt, in 0.25 degree steps."""
        step = round(math.degrees(min(HIGH, max(LOW, pitch))) * 4)
        if step not in self.views:
            p = math.radians(step / 4)
            c, s = math.cos(p), math.sin(p)
            rot = np.array([[0.0, -s, c], [-1.0, 0.0, 0.0], [0.0, -c, -s]])
            warp, size = build_bev_warp_matrix(self.k, rot, self.position, X_MIN, X_MAX, -Y_MAX, Y_MAX, RES)
            valid = compute_bev_valid_mask(warp, size, self.image_size, rot, self.position, X_MAX, Y_MAX, RES)
            self.views[step] = (warp, size, valid)
        return self.views[step]

    def ground(self, u, v, pitch):
        """Floor point (x, y) seen at a picture point, for a given tilt."""
        right = (u - self.k[0, 2]) / self.k[0, 0]
        down = (v - self.k[1, 2]) / self.k[1, 1]
        c, s = math.cos(pitch), math.sin(pitch)
        drop = s + c * down
        if drop < 0.02:
            return None
        scale = self.position[2] / drop
        return self.position[0] + scale * (c - s * down), self.position[1] - scale * right

    @staticmethod
    def well_seen(mask, fits):
        """True when a long enough piece of BOTH tapes is really visible."""
        rows, cols = np.nonzero(mask)
        for fit in fits:
            seen = np.unique(rows[np.abs(cols - np.polyval(fit, rows)) < 0.03 / RES])
            if len(seen) * RES < MIN_LENGTH or X_MAX - np.percentile(seen, 5) * RES < MIN_FAR:
                return False
        return True

    def attempt(self, image, pitch):
        """Find both tapes with one tilt guess, then solve for the real tilt."""
        warp, size, valid = self.view(pitch)
        bev = cv2.warpPerspective(image, warp, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(200, 200, 200))
        fits = []
        found = detect_physical_lane(bev, valid, X_MAX, Y_MAX, RES, self.lookahead, self.spacing,
                                     self.center, self.heading, fits_out=fits)
        base = {'bev': bev, 'valid': valid, 'mask': found[4], 'points': found[3], 'lateral': None}
        if found[0] is None:
            return base
        lines = []
        for fit in fits:
            ends = []
            for x in (0.45, 0.85):
                row = (X_MAX - x) / RES
                u, v, w = warp @ np.array([np.polyval(fit, row), row, 1.0])
                ends.append((u / w, v / w))
            lines.append(ends)
        (a, b), (c, d) = lines
        left, right = (b[0] - a[0]) / (b[1] - a[1]), (d[0] - c[0]) / (d[1] - c[1])
        if abs(left - right) < 0.3:
            return base
        meet = ((c[0] - right * c[1]) - (a[0] - left * a[1])) / (left - right)
        real = math.atan((self.k[1, 2] - meet) / self.k[1, 1])
        if not LOW <= real <= HIGH:
            return base
        middle = []
        for ends in lines:
            p, q = self.ground(*ends[0], real), self.ground(*ends[1], real)
            if p is None or q is None or abs(q[0] - p[0]) < 0.05:
                return base
            slope = (q[1] - p[1]) / (q[0] - p[0])
            middle.append((p[1] + slope * (self.lookahead - p[0]), slope))
        slope = (middle[0][1] + middle[1][1]) / 2
        width = (middle[0][0] - middle[1][0]) * math.cos(math.atan(slope))
        # A wrong pair (a box edge, a reflection) almost never has the real lane width.
        if abs(width / self.spacing - 1) > 0.08:
            return base
        base.update(lateral=(middle[0][0] + middle[1][0]) / 2, heading=math.atan(slope), pitch=real, width=width,
                    strong=self.well_seen(found[4], fits))
        return base

    def look(self, image, tape_end=True, hint=None):
        """hint: (lateral, heading) of the wanted lane, so the neighbouring lane is not taken."""
        if hint is not None:
            self.center, self.heading = hint
        best = self.attempt(image, self.pitch)
        if best['lateral'] is None:
            # The mount moved: try two other tilts per picture, a different pair each time.
            steps = ((1.5, -1.5), (3.0, -3.0))[self.turn % 2]
            self.turn += 1
            for step in steps:
                other = self.attempt(image, self.pitch + math.radians(step))
                if other['lateral'] is not None:
                    best = other
                    break
        if best['lateral'] is not None and abs(best['pitch'] - self.pitch) > math.radians(0.8):
            again = self.attempt(image, best['pitch'])
            if again['lateral'] is not None:
                best = again
        best['end'] = None
        if best['lateral'] is not None and self.seen >= 20 and self.missed < 6 and hint is None:
            # The lane cannot jump between two pictures: such an answer is a wrong pair.
            if (abs(best['lateral'] - self.center) > 0.08 or abs(best['heading'] - self.heading) > math.radians(7)
                    or abs(best['pitch'] - self.pitch) > math.radians(3)):
                best['lateral'] = None
        if best['lateral'] is not None:
            # Each picture already uses its own exact tilt; the view itself moves slowly, so it stays steady.
            self.pitch += (0.6 if self.seen < 10 else 0.15) * (best['pitch'] - self.pitch)
            self.center, self.heading, self.missed = best['lateral'], best['heading'], 0
            if best['strong']:
                # Follow the real tape spacing, quickly at first and then slowly.
                self.seen += 1
                self.spacing += max(0.02, 1 / (self.seen + 2)) * (best['width'] - self.spacing)
                self.spacing = min(0.47, max(0.36, self.spacing))
            if tape_end:
                best['end'] = estimate_tape_end(best['mask'], best['valid'], best['points'], X_MAX, Y_MAX, RES,
                                                self.spacing)
        else:
            self.missed += 1
            if self.missed >= 15:
                self.center = self.heading = None
                if self.missed % 5 == 0 and (self.seen < 60 or self.missed >= 45):
                    # Perhaps the lane is wider or narrower than expected.
                    self.spacing = WIDTHS[(self.missed // 5) % len(WIDTHS)]
                    self.seen = 0
            if self.missed >= 45:
                self.pitch = self.start_pitch
        return best
