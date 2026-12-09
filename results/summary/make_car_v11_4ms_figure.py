import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
BG = "#fcfcfb"
R = Path("results/levine_self_straight")
V11 = R / "car-levine-v11-laptop-4-20261209-133625"
BICYCLE = R / "car-levine-bicycle-laptop-4-20261209-124715"
EXCLUDED = {"v11": (6,), "bicycle": (8, 10, 15)}
CAUSE = {6: ("object near the car at the start", "s")}
SLID = ("slid wide", "X")


def load(run):
    rows = [json.loads(line) for line in open(run / "trajectories/index.jsonl")]
    for r in rows:
        data = np.load(run / "trajectories" / r["file"])
        r["states"] = data["cartesian"]
        r["s"] = data["frenet"][:, 0]
    return rows


def corner_speed(r):
    inside = (r["s"] > 3) & (r["s"] < 9)
    return r["states"][inside, 3].mean() if inside.any() else np.nan


rows = load(V11)
warm = [r for r in rows if r["attempt_id"] <= 3]
learned = [r for r in rows if r["attempt_id"] > 3]
warm_mean = np.mean([r["duration"] for r in warm])
done = [r for r in learned if r["outcome"] == "success"]
missed = [r for r in learned if r["outcome"] != "success"]
times = [r["duration"] for r in done]
counted = [r for r in learned if r["attempt_id"] not in EXCLUDED["v11"]]

fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
ax = fig.add_axes([0.06, 0.25, 0.52, 0.55])
mp = fig.add_axes([0.62, 0.04, 0.36, 0.74])
fig.text(0.06, 0.96, "Real car, world model v11: steadier laps, but it still slides wide at 4 m/s",
         fontsize=15, weight="bold", color=INK, va="top")
fig.text(0.06, 0.905,
         f"Levine, 9 December, speed cap 4 m/s, the same warm-up laps as the bicycle run. Learned laps up to "
         f"{100 * (1 - min(times) / warm_mean):.0f}% faster than the warm-up (median {np.median(times):.1f} s against {warm_mean:.1f} s),\n"
         f"{len(done)} of {len(counted)} learned attempts finished. The failures are spread over three places of the lap, "
         "not only the first left corner.", fontsize=10.5, color=MUTED, va="top")

ax.set_facecolor(BG)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.plot([r["attempt_id"] for r in warm], [r["duration"] for r in warm], "--o", color=BLUE, linewidth=1.2,
        markersize=7, markerfacecolor=BG, markeredgewidth=1.8, label=f"warm-up lap (2 m/s), average {warm_mean:.1f} s")
ax.plot([r["attempt_id"] for r in done], times, "o", color=BLUE, markersize=8,
        label=f"learned lap finished, median {np.median(times):.1f} s")
for r in done:
    ax.text(r["attempt_id"], r["duration"] + 0.5, f"{r['duration']:.1f}", ha="center", fontsize=9, color=INK)
ax.axhline(warm_mean, color=BLUE, linestyle=":", linewidth=1)
seen = set()
for r in missed:
    name, marker = CAUSE.get(r["attempt_id"], SLID)
    grey = r["attempt_id"] in CAUSE
    ax.plot(r["attempt_id"], 20.6, marker, color=MUTED if grey else BLUE, markersize=9,
            markerfacecolor=BG if grey else BLUE, markeredgewidth=1.8, linestyle="none",
            label=None if name in seen else f"not finished: {name}")
    seen.add(name)
last = max(r["attempt_id"] for r in rows)
ax.axvline(3.5, color=MUTED, linewidth=1)
ax.text(2, 35.4, "warm-up", ha="center", fontsize=10, color=MUTED)
ax.text((4 + last) / 2, 35.4, "learned attempts", ha="center", fontsize=10, color=MUTED)
ax.set_ylim(19.5, 36)
ax.set_xlim(0.3, last + 0.7)
ax.set_xticks(range(1, last + 1))
ax.set_xlabel("attempt", color=MUTED)
ax.set_ylabel("lap time [s]", color=MUTED)
ax.tick_params(colors=MUTED)
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)

image = np.asarray(Image.open("tracks/levine_self_straight/levine_self_straight_map.png"))
x0, y0, res = -12.588, -7.114, 0.05
extent = (x0, x0 + image.shape[1] * res, y0, y0 + image.shape[0] * res)
mp.imshow(np.where(image < 90, 60, np.where(image > 220, 252, 226)), cmap="gray", vmin=0, vmax=255,
          extent=extent, origin="upper", interpolation="nearest")
for r in done:
    mp.plot(r["states"][:, 0], r["states"][:, 1], color=BLUE, linewidth=0.8, alpha=0.45)
for r in missed:
    p = r["states"]
    name, marker = CAUSE.get(r["attempt_id"], SLID)
    grey = r["attempt_id"] in CAUSE
    mp.plot(p[:, 0], p[:, 1], color=MUTED if grey else BLUE, linewidth=1.4)
    mp.plot(p[-1, 0], p[-1, 1], marker, color=MUTED if grey else BLUE, markersize=9,
            markerfacecolor=BG if grey else BLUE, markeredgewidth=1.8)
ends = np.array([r["s"][-1] for r in missed if r["attempt_id"] not in CAUSE])
first = int(((ends > 4) & (ends < 11)).sum())
top = int(((ends > 14) & (ends < 20)).sum())
bottom = int((ends > 35).sum())
mp.annotate("start / finish", xy=(7.7, 15.8), xytext=(10.5, 13.0), fontsize=9, color=MUTED,
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
mp.annotate(f"first left corner: {first}", xy=(8.0, 22.6), xytext=(0.5, 18.5),
            fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.8))
mp.annotate(f"top: {top}", xy=(1.2, 23.4), xytext=(-5.5, 25.5),
            fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.8))
mp.annotate(f"bottom corners: {bottom}", xy=(-4.4, 1.6), xytext=(-1.5, 6.0),
            fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.8))
mp.set_aspect("equal")
mp.set_xlim(-6.5, 13.5)
mp.set_ylim(-1.5, 27.0)
mp.axis("off")
mp.set_title("where the learned attempts ended\n(thin lines = finished laps)", fontsize=10, color=MUTED)
fig.savefig("results/summary/car-v11-4ms.png", dpi=150)
fig.savefig("results/summary/car-v11-4ms.svg")

fig, ax = plt.subplots(figsize=(11, 6.2), facecolor=BG)
fig.subplots_adjust(left=0.08, right=0.97, top=0.8, bottom=0.2)
fig.text(0.08, 0.95, "After four slides in a row, v11 slowed down at the first left corner; the bicycle model kept speeding up",
         fontsize=14, weight="bold", color=INK, va="top")
fig.text(0.08, 0.885, "Average speed between 3 and 9 m into the lap (the first left corner), each learned attempt. Real car, "
         "9 December, speed cap 4 m/s.\nFilled = finished the lap, cross = slid out somewhere on the lap. "
         "Attempts stopped by a person or object are left out.", fontsize=10.5, color=MUTED, va="top")
ax.set_facecolor(BG)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
for name, run, colour in (("bicycle model (fixed grip)", BICYCLE, ORANGE), ("world model v11", V11, BLUE)):
    picked = [r for r in load(run) if r["attempt_id"] > 3 and r["attempt_id"] not in EXCLUDED["v11" if run == V11 else "bicycle"]]
    picked = [r for r in picked if not np.isnan(corner_speed(r))]
    ids = [r["attempt_id"] for r in picked]
    speed = [corner_speed(r) for r in picked]
    ax.plot(ids, speed, "-", color=colour, linewidth=1.5, label=name)
    for i, v, r in zip(ids, speed, picked):
        ok = r["outcome"] == "success"
        ax.plot(i, v, "o" if ok else "X", color=colour, markersize=8 if ok else 9, markerfacecolor=colour)
ax.axvspan(12.5, 15.5, color=BLUE, alpha=0.08)
ax.text(14, 1.6, "v11 after four slides\nin a row (9-12)", ha="center", fontsize=9, color=INK)
ax.set_xlabel("attempt", color=MUTED)
ax.set_ylabel("average speed in the corner [m/s]", color=MUTED)
ax.set_ylim(1.4, 3.6)
ax.set_xticks(range(4, 22))
ax.tick_params(colors=MUTED)
ax.legend(frameon=False, fontsize=10, loc="lower right")
fig.savefig("results/summary/car-corner-speed-v11-vs-bicycle.png", dpi=150)
fig.savefig("results/summary/car-corner-speed-v11-vs-bicycle.svg")
