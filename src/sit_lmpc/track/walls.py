"""Wall contact from the measured wall distances in a track's centre-line file (x, y, right width, left width)."""

import numpy as np


def cleaned(widths, s, window, minimum, length):
    """Widths below `minimum` are map noise (a blob in the corridor or a gap read as 0): replace them with the median of
    the valid widths within `window` metres along the lap (wrapping around the finish)."""
    widths = np.asarray(widths, dtype=float).copy()
    valid = widths >= minimum
    if not valid.any():
        raise ValueError("no usable wall distances in the track file")
    for i in np.flatnonzero(~valid):
        gap = np.abs(s - s[i])
        gap = np.minimum(gap, length - gap)
        near = valid & (gap <= window)
        widths[i] = np.median(widths[near]) if near.any() else np.median(widths[valid])
    return widths


class WallCheck:
    def __init__(self, centerline_csv, corners, margin=0.0, window=1.0, minimum=0.3):
        data = np.loadtxt(centerline_csv, delimiter=",", comments="#")
        points = data[:, :2]
        closed = np.vstack((points, points[:1]))
        s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))))
        self.length = float(s[-1])
        self.s = s
        self.right = np.append(cleaned(data[:, 2], s[:-1], window, minimum, self.length), 0.0)
        self.left = np.append(cleaned(data[:, 3], s[:-1], window, minimum, self.length), 0.0)
        self.right[-1], self.left[-1] = self.right[0], self.left[0]
        self.corners = np.asarray(corners, dtype=float)
        self.margin = float(margin)

    def walls(self, s):
        s = float(s) % self.length
        return float(np.interp(s, self.s, self.right)), float(np.interp(s, self.s, self.left))

    def contact(self, s, ey, heading_error):
        """True when a body corner is within `margin` of (or past) the measured wall on its side."""
        right, left = self.walls(s)
        sides = ey + self.corners[:, 0] * np.sin(heading_error) + self.corners[:, 1] * np.cos(heading_error)
        return bool(sides.max() > left - self.margin or sides.min() < -(right - self.margin))
