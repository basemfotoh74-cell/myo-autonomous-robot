"""Detect a parallel pair of tape boundaries in the physical floor view."""
import math
import cv2
import numpy as np


def make_tape_mask(bev, valid_mask, resolution=0.005):
    """Mark narrow strips that are darker than the floor on BOTH sides.

    Smoothing along the travel direction removes floor speckle. Comparing with
    both sides rejects wide dark objects (shoes, boxes, shadows) and glare.
    """
    gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY).astype(np.float32)
    along = max(3, round(0.06 / resolution) | 1)
    gray = cv2.blur(gray, (3, along))
    side = round(0.045 / resolution)
    left = np.roll(gray, side, axis=1)
    right = np.roll(gray, -side, axis=1)
    contrast = np.minimum(left, right) - gray
    relative = contrast / np.maximum(np.minimum(left, right), 30.0)
    reach = np.ones((1, 2 * side + 1), np.uint8)
    inside = cv2.erode((valid_mask > 0).astype(np.uint8), reach,
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return ((contrast > 7) & (relative > 0.08) & (inside > 0)).astype(np.uint8) * 255


def detect_physical_lane(bev, valid_mask, x_max, y_max, resolution, lookahead_x,
                         lane_spacing, previous_center_y=None, previous_heading=None,
                         *, short_segments=False, fits_out=None):
    """Find two parallel tapes at the known spacing by searching both together."""
    mask = make_tape_mask(bev, valid_mask, resolution)
    empty = (None, None, 0, [], mask)
    rows, cols = np.nonzero(mask)
    if len(rows) < 30:
        return empty
    width = mask.shape[1]
    reference_row = (x_max - lookahead_x) / resolution
    need = (0.15 if short_segments else 0.25) / resolution
    step = 3  # The mask is already smoothed along rows, so sparse rows are enough.
    sparse = rows % step == 0
    r, c = rows[sparse] // step, cols[sparse]
    height = mask.shape[0] // step + 1
    expected_gap = lane_spacing / resolution
    gaps = np.arange(round(0.88 * expected_gap), round(1.12 * expected_gap) + 1)
    first = np.arange(width - gaps[-1])
    second = first[None, :] + gaps[:, None]
    center = first[None, :] + gaps[:, None] / 2
    penalty = np.abs(gaps - expected_gap)[:, None].astype(float)
    if previous_center_y is not None:
        jump = np.abs((y_max / resolution - center) * resolution - previous_center_y)
        penalty = penalty + 0.5 * jump / resolution
        penalty[jump > 0.15] = np.inf
    else:
        penalty = penalty + 0.1 * np.abs(center - y_max / resolution)
    best = None
    # Steep lines appear only while changing lane, when their direction is already known.
    steep = 0.75 if previous_heading is not None else 0.45
    for slope in np.linspace(-steep, steep, round(steep / 0.0075) + 1):
        if previous_heading is not None and abs(math.atan(slope) - previous_heading) > math.radians(12):
            continue
        shifted = np.rint(c - slope * (r * step - reference_row)).astype(np.int64)
        ok = (shifted >= 1) & (shifted < width - 1)
        # Count each image row once per column, so support is tape LENGTH.
        cells = np.zeros((height, width), bool)
        for offset in (-1, 0, 1):
            cells[r[ok], shifted[ok] + offset] = True
        length = step * np.count_nonzero(cells, axis=0)
        a, b = length[first][None, :], length[second]
        weakest = np.minimum(a, b)
        score = np.where(weakest >= need, weakest + 0.25 * np.maximum(a, b) - penalty, -np.inf)
        index = int(np.argmax(score))
        value = score.flat[index]
        if np.isfinite(value) and (best is None or value > best[0]):
            g, left = np.unravel_index(index, score.shape)
            best = (value, slope, int(left), int(left + gaps[g]))
    if best is None:
        return empty
    _, slope, left_col, right_col = best
    fits = []
    for column in (left_col, right_col):
        fit = np.array([slope, column - slope * reference_row])
        for band in (0.02, 0.015):
            near = np.abs(cols - np.polyval(fit, rows)) < band / resolution
            if np.count_nonzero(near) < 20 or np.ptp(rows[near]) < need:
                return empty
            fit = np.polyfit(rows[near], cols[near], 1)
        fits.append(fit)
    left_fit, right_fit = fits
    gap = np.polyval(right_fit - left_fit, reference_row) * resolution
    if abs(left_fit[0] - right_fit[0]) > 0.12 or not 0.82 < gap / lane_spacing < 1.18:
        return empty
    if fits_out is not None:
        fits_out.extend(fits)
    center = (left_fit + right_fit) / 2
    half_width = 0.035 / resolution
    keep = ((np.abs(cols - np.polyval(left_fit, rows)) <= half_width)
            | (np.abs(cols - np.polyval(right_fit, rows)) <= half_width))
    clean_mask = np.zeros_like(mask)
    clean_mask[rows[keep], cols[keep]] = 255
    lateral = (y_max / resolution - np.polyval(center, reference_row)) * resolution
    heading = math.atan(center[0])
    points = [(x_max - row * resolution, y_max - np.polyval(center, row) * resolution)
              for row in range(0, bev.shape[0], 4)]
    return float(lateral), float(heading), 2, points, clean_mask


def reaches_lookahead(mask, center_points, x_max, y_max, resolution, lookahead_x, lane_spacing):
    """True when both tapes are really seen around the lookahead point, not extrapolated to it."""
    points = np.asarray(center_points)
    order = np.argsort(points[:, 0])
    rows = np.arange(round((x_max - lookahead_x - 0.05) / resolution), round((x_max - lookahead_x + 0.15) / resolution))
    center = np.interp(x_max - rows * resolution, points[order, 0], points[order, 1])
    cols = np.arange(mask.shape[1])
    for side in (-1, 1):
        expected = (y_max - center - side * lane_spacing / 2) / resolution
        band = np.abs(cols[None, :] - expected[:, None]) <= 0.05 / resolution
        if np.mean(np.any((mask[rows] > 0) & band, axis=1)) < 0.6:
            return False
    return True


def estimate_tape_end(mask, valid_mask, center_points, x_max, y_max, resolution, lane_spacing):
    """Return the shared forward endpoint when the floor ahead is also visible."""
    points = np.asarray(center_points)
    rows = np.arange(mask.shape[0])
    order = np.argsort(points[:, 0])
    center = np.interp(x_max - rows * resolution, points[order, 0], points[order, 1])
    cols = np.arange(mask.shape[1])
    look_past = round(0.16 / resolution)
    look_back = round(0.16 / resolution)
    endpoints = []
    for side in (-1, 1):
        expected = (y_max - center - side * lane_spacing / 2) / resolution
        band = np.abs(cols[None, :] - expected[:, None]) <= 0.065 / resolution
        present = np.any((mask > 0) & band, axis=1)
        middle = np.rint(expected).astype(int)
        visible = ((middle >= 0) & (middle < mask.shape[1])
                   & (valid_mask[rows, middle.clip(0, mask.shape[1] - 1)] > 0))
        for row in np.flatnonzero(present):
            if row < look_past or row + look_back > len(rows):
                continue
            if not np.all(visible[row - look_past:row]):
                continue
            if np.mean(present[row - look_past:row]) > 0.04:
                continue
            if np.mean(present[row:row + look_back]) < 0.55:
                continue
            endpoints.append(x_max - row * resolution)
            break
    if len(endpoints) != 2 or abs(endpoints[0] - endpoints[1]) > 0.10:
        return None
    return sum(endpoints) / 2
