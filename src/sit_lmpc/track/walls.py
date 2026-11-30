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


class MapContact:
    """Wall contact on the occupancy map itself (the particle-filter map on the car, the sim map in the sim): the car
    body touches a wall when a point on its outline lies within `margin` of a pixel that is not free (occupied or
    unknown, by the map's free_thresh)."""

    def __init__(self, map_yaml, corners, margin=0.0, points_per_side=4):
        from pathlib import Path

        import yaml
        from PIL import Image
        from scipy.ndimage import distance_transform_edt

        map_yaml = Path(map_yaml)
        spec = yaml.safe_load(map_yaml.read_text())
        image = np.asarray(Image.open(map_yaml.parent / spec["image"]).convert("L"), dtype=float) / 255.0
        occupancy = image if spec.get("negate", 0) else 1.0 - image
        free = occupancy < float(spec.get("free_thresh", 0.196))
        self.resolution = float(spec["resolution"])
        self.origin = np.asarray(spec["origin"][:2], dtype=float)
        self.rows = free.shape[0]
        self.distance = distance_transform_edt(free) * self.resolution
        corners = np.asarray(corners, dtype=float)
        order = corners[[0, 1, 3, 2]]
        outline = []
        for k in range(4):
            start, end = order[k], order[(k + 1) % 4]
            for t in np.linspace(0.0, 1.0, points_per_side, endpoint=False):
                outline.append(start + t * (end - start))
        self.outline = np.asarray(outline)
        self.margin = float(margin)

    def clearance(self, x, y, yaw):
        """Smallest distance from the car's outline to a non-free pixel, in metres (0 when touching)."""
        c, s = np.cos(yaw), np.sin(yaw)
        px = x + self.outline[:, 0] * c - self.outline[:, 1] * s
        py = y + self.outline[:, 0] * s + self.outline[:, 1] * c
        cols = np.floor((px - self.origin[0]) / self.resolution).astype(int)
        rows = self.rows - 1 - np.floor((py - self.origin[1]) / self.resolution).astype(int)
        inside = (rows >= 0) & (rows < self.distance.shape[0]) & (cols >= 0) & (cols < self.distance.shape[1])
        if not inside.all():
            return 0.0
        return float(self.distance[rows, cols].min())

    def contact(self, x, y, yaw):
        return self.clearance(x, y, yaw) <= self.margin
