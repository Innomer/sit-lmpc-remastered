"""A raceline pulled toward the centre line: its sideways offset from the centre line is limited to --max-offset (then
smoothed), so a car following it keeps room to the planner's track limit (planner.half_width). Writes an x,y,v CSV for
scripts/make_track.py.

    python scripts/margin_raceline.py --raceline tracks/levine_self_again/levine_self_again_raceline.csv \
        --centerline tracks/levine_self_again/levine_self_again_centerline.csv --max-offset 0.2 --out /tmp/margin.csv
    python scripts/make_track.py --raceline /tmp/margin.csv --map tracks/levine_self_again/levine_self_again_map.yaml \
        --name levine_self_margin --plot
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_track import resample, smooth, tangents


def load(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        values = [float(value) for value in line.replace(";", ",").split(",")]
        if len(values) >= 6:
            rows.append([values[1], values[2], values[5]])
        else:
            rows.append(values[:3] if len(values) >= 3 else values[:2] + [1.0])
    return np.asarray(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raceline", required=True)
    parser.add_argument("--centerline", required=True)
    parser.add_argument("--max-offset", type=float, default=0.2)
    parser.add_argument("--spacing", type=float, default=0.1)
    parser.add_argument("--smooth", type=float, default=1.5)
    parser.add_argument("--path-smooth", type=float, default=2.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    centre = np.loadtxt(args.centerline, delimiter=",", comments="#")[:, :2]
    centre = resample(centre, args.spacing / 2)
    normals = tangents(centre) @ np.array([[0.0, 1.0], [-1.0, 0.0]])
    points = resample(load(args.raceline), args.spacing)
    nearest = np.zeros(len(points), dtype=int)
    offset = np.zeros(len(points))
    for i in range(len(points)):
        nearest[i] = int(np.argmin(np.hypot(centre[:, 0] - points[i, 0], centre[:, 1] - points[i, 1])))
        offset[i] = float(np.dot(points[i, :2] - centre[nearest[i]], normals[nearest[i]]))
    window = max(int(round(args.smooth / 2 / args.spacing)), 1)
    clamped = smooth(np.clip(offset, -args.max_offset, args.max_offset)[:, None], window)[:, 0]
    moved = points.copy()
    moved[:, :2] = centre[nearest] + normals[nearest] * clamped[:, None]
    path_window = max(int(round(args.path_smooth / 2 / args.spacing)), 1)
    moved[:, :2] = smooth(moved[:, :2], path_window)
    np.savetxt(args.out, moved, delimiter=",", fmt="%.5f", header="x_m, y_m, v_mps")
    print(f"offset from the centre line: before max {np.abs(offset).max():.2f} m (95th percentile "
          f"{np.percentile(np.abs(offset), 95):.2f}), after max {np.abs(clamped).max():.2f} m")
    print(f"moved {np.mean(np.abs(clamped - offset) > 0.01):.0%} of the points")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
