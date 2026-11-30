"""Timing on the real car from a bag (extract_car_bag.py) and the run's car_log.npz: how late each signal is, and how
stale the state the planner used was.

    python scripts/check_car_lags.py signals.npz results/car/<run>/car_log.npz --out results/car/<run>/lags.png

1. Transport: receive time minus header stamp per topic.
2. Signal lags while driving (cross-correlation on a 200 Hz grid, receive times): gyro yaw rate against the yaw rate
   from the PF pose, against the VESC odom yaw rate, and against the yaw rate the steering command asks for
   (speed * tan(steering) / wheelbase); speed command against measured wheel speed.
   A positive lag means the second signal comes later.
3. The planner's inputs (car_log, aligned to the bag by its steering command): its IMU yaw rate, pose and speed
   against the bag's own signals at the same moment, i.e. how old they were when used.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

WHEELBASE = 0.33
RATE = 200.0
INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")


def smooth(x, seconds):
    n = max(1, int(round(seconds * RATE)))
    return np.convolve(x, np.ones(n) / n, mode="same")


def lag_of(a, b, mask, window=0.6):
    """Lag (s) of b behind a that best lines them up, with the correlation there."""
    a = (a - a[mask].mean()) / (a[mask].std() + 1e-9)
    b = (b - b[mask].mean()) / (b[mask].std() + 1e-9)
    shifts = np.arange(-int(window * RATE), int(window * RATE) + 1)
    scores = []
    for k in shifts:
        if k >= 0:
            m = mask[:len(mask) - k] & mask[k:]
            scores.append(np.mean(a[:len(a) - k][m] * b[k:][m]))
        else:
            m = mask[-k:] & mask[:k]
            scores.append(np.mean(a[-k:][m] * b[:k][m]))
    scores = np.asarray(scores)
    best = int(np.argmax(scores))
    return shifts[best] / RATE, scores[best], shifts / RATE, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("signals")
    parser.add_argument("car_log")
    parser.add_argument("--out", default=None)
    parser.add_argument("--yaw-axis", type=int, default=1, help="gyro axis that is yaw (RealSense: 1, sign from data)")
    args = parser.parse_args()
    s = np.load(args.signals)
    imu, pf, odom, drive = s["imu"], s["pf"], s["odom"], s["drive"]

    print("1. Transport: receive time - header stamp, median / p90 [ms]")
    for name in ("imu", "pf", "odom", "drive", "scan"):
        if name in s.files:
            d = (s[name][:, 0] - s[name][:, 1]) * 1000
            print(f"   {name:6s} {np.median(d):8.1f} / {np.percentile(d, 90):8.1f}   ({len(d) / (s[name][-1, 0] - s[name][0, 0]):.0f} Hz)")

    start = max(imu[0, 0], pf[0, 0], odom[0, 0], drive[0, 0])
    end = min(imu[-1, 0], pf[-1, 0], odom[-1, 0], drive[-1, 0])
    t = np.arange(start, end, 1 / RATE)
    gyro_raw = np.interp(t, imu[:, 0], imu[:, 2 + args.yaw_axis])
    pf_yaw = np.interp(t, pf[:, 0], np.unwrap(pf[:, 4]))
    pf_rate = smooth(np.gradient(pf_yaw, 1 / RATE), 0.08)
    speed = np.interp(t, odom[:, 0], odom[:, 2])
    odom_rate = np.interp(t, odom[:, 0], odom[:, 3])
    steer = np.interp(t, drive[:, 0], drive[:, 3])
    speed_cmd = np.interp(t, drive[:, 0], drive[:, 2])
    command_rate = speed * np.tan(steer) / WHEELBASE
    moving = speed > 0.8
    sign = np.sign(np.corrcoef(gyro_raw[moving], pf_rate[moving])[0, 1])
    gyro = smooth(sign * gyro_raw, 0.02)
    print(f"\n   gyro yaw = {'+' if sign > 0 else '-'}axis {args.yaw_axis}; {moving.mean():.0%} of the time moving > 0.8 m/s")

    pairs = [("gyro -> PF pose yaw rate", gyro, pf_rate),
             ("gyro -> VESC odom yaw rate", gyro, odom_rate),
             ("steering command -> gyro (actuation)", command_rate, gyro),
             ("speed command -> wheel speed", speed_cmd, speed)]
    print("\n2. Signal lags while moving (positive: the second comes later)")
    curves = []
    for name, a, b in pairs:
        lag, score, shifts, scores = lag_of(a, b, moving)
        curves.append((name, shifts, scores, lag))
        print(f"   {name:40s} {lag * 1000:6.0f} ms  (correlation {score:.2f})")

    log = np.load(args.car_log, allow_pickle=True)
    columns = list(log["columns"])
    L = log["log"]
    lt = L[:, columns.index("time")]
    log_steer = L[:, columns.index("steering_command")]
    coarse = np.interp(t, drive[:, 0], drive[:, 3])
    best = None
    for offset in np.arange(t[0] - lt[-1], t[-1] - lt[0], 0.5):
        tt = lt + offset
        inside = (tt > t[0]) & (tt < t[-1])
        if inside.sum() < len(lt) * 0.3:
            continue
        err = np.mean(np.abs(np.interp(tt[inside], t, coarse) - log_steer[inside]))
        if best is None or err < best[0]:
            best = (err, offset)
    for step in (0.05, 0.002):
        centre = best[1]
        for offset in np.arange(centre - 20 * step, centre + 20 * step, step):
            tt = lt + offset
            inside = (tt > t[0]) & (tt < t[-1])
            err = np.mean(np.abs(np.interp(tt[inside], t, coarse) - log_steer[inside]))
            if err < best[0]:
                best = (err, offset)
    offset = best[1]
    tt = lt + offset
    inside = (tt > t[0] + 1) & (tt < t[-1] - 1) & (L[:, columns.index("speed")] > 0.8)
    print(f"\n3. The planner's inputs (car_log aligned to the bag by its steering command, mean mismatch {best[0]:.4f} rad)")
    used = {"IMU yaw rate": (L[:, columns.index("imu_yaw_rate")], gyro),
            "speed": (L[:, columns.index("speed")], speed),
            "PF yaw (heading)": (np.unwrap(L[:, columns.index("yaw")]), pf_yaw)}
    for name, (value, signal) in used.items():
        ages = np.arange(-0.1, 0.6, 0.005)
        errors = [np.median(np.abs(value[inside] - np.interp(tt[inside] - age, t, signal))) for age in ages]
        age = ages[int(np.argmin(errors))]
        print(f"   {name:18s} matches the bag signal from {age * 1000:5.0f} ms earlier (median mismatch {min(errors):.3f})")

    if args.out:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        for k, (name, shifts, scores, lag) in enumerate(curves):
            axes[0].plot(shifts * 1000, scores, color=COLORS[k], lw=2, label=f"{name}: {lag * 1000:.0f} ms")
            axes[0].axvline(lag * 1000, color=COLORS[k], ls=":", lw=1)
        axes[0].axvline(200, color=INK, ls="--", lw=1, label="planner's assumed actuation delay 200 ms")
        axes[0].set_xlabel("lag of the second signal [ms]", color=INK)
        axes[0].set_ylabel("correlation", color=INK)
        axes[0].set_title("Signal lags while moving", fontsize=11, color=INK, loc="left")
        axes[0].legend(fontsize=8)
        busy = np.convolve(np.abs(gyro) * moving, np.ones(int(12 * RATE)), mode="valid")
        first = t[int(np.argmax(busy))]
        window = (t >= first) & (t < first + 12)
        x = t[window] - t[window][0]
        axes[1].plot(x, command_rate[window], color=COLORS[2], lw=1.5, label="yaw rate the steering command asks for")
        axes[1].plot(x, gyro[window], color=INK, lw=1.8, label="gyro")
        axes[1].plot(x, pf_rate[window], color=COLORS[0], lw=1.5, label="from PF pose")
        logged = (tt > t[window][0]) & (tt < t[window][-1])
        axes[1].plot(tt[logged] - t[window][0], L[logged, columns.index("imu_yaw_rate")], ".", color=COLORS[1], ms=4,
                     label="IMU yaw rate the planner used")
        axes[1].set_xlabel("time [s]", color=INK)
        axes[1].set_ylabel("yaw rate [rad/s]", color=INK)
        axes[1].set_title("12 s of driving", fontsize=11, color=INK, loc="left")
        axes[1].legend(fontsize=8)
        for ax in axes:
            ax.grid(True, color=GRID, lw=0.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=9)
        fig.savefig(args.out, dpi=120, bbox_inches="tight", facecolor="white")
        print("saved", args.out)


if __name__ == "__main__":
    main()
