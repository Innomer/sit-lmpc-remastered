import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ORANGE = "#eb6834"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
BG = "#fcfcfb"
RUN = Path("results/levine_self_straight/car-levine-bicycle-laptop-4-20261209-124715")
CAUSE = {
    8: ("person or object near the car", "s"),
    10: ("person or object near the car", "s"),
    15: ("did not start", "D"),
    19: ("slid wide, planning slowed (low battery)", "^"),
    20: ("slid wide, planning slowed (low battery)", "^"),
}
SLID = ("slid wide in a corner", "X")

rows = [json.loads(line) for line in open(RUN / "trajectories/index.jsonl")]
warm = [r for r in rows if r["attempt_id"] <= 3]
learned = [r for r in rows if r["attempt_id"] > 3]
warm_mean = np.mean([r["duration"] for r in warm])
done = [r for r in learned if r["outcome"] == "success"]
missed = [r for r in learned if r["outcome"] != "success"]
times = [r["duration"] for r in done]
counted = [r for r in learned if r["attempt_id"] not in (8, 10, 15)]

fig = plt.figure(figsize=(14, 7.2), facecolor=BG)
ax = fig.add_axes([0.06, 0.25, 0.52, 0.55])
mp = fig.add_axes([0.62, 0.04, 0.36, 0.74])
fig.text(0.06, 0.96, "Real car, bicycle model with a fixed grip: fast at first, then it kept sliding wide",
         fontsize=15, weight="bold", color=INK, va="top")
fig.text(0.06, 0.905,
         f"Levine, 9 December, speed cap 4 m/s, warm-up at 2 m/s. Learned laps up to {100 * (1 - min(times) / warm_mean):.0f}% faster than the warm-up "
         f"(median {np.median(times):.1f} s against {warm_mean:.1f} s),\n"
         f"but only {len(done)} of {len(counted)} learned attempts finished, and none after attempt 11. The model's grip stays fixed, "
         "so the planner keeps entering the first left corner too fast.", fontsize=10.5, color=MUTED, va="top")

ax.set_facecolor(BG)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.plot([r["attempt_id"] for r in warm], [r["duration"] for r in warm], "--o", color=ORANGE, linewidth=1.2,
        markersize=7, markerfacecolor=BG, markeredgewidth=1.8, label=f"warm-up lap (2 m/s), average {warm_mean:.1f} s")
ax.plot([r["attempt_id"] for r in done], times, "o", color=ORANGE, markersize=8,
        label=f"learned lap finished, median {np.median(times):.1f} s")
for r in done:
    ax.text(r["attempt_id"], r["duration"] + 0.5, f"{r['duration']:.1f}", ha="center", fontsize=9, color=INK)
ax.axhline(warm_mean, color=ORANGE, linestyle=":", linewidth=1)
seen = set()
for r in missed:
    name, marker = CAUSE.get(r["attempt_id"], SLID)
    ax.plot(r["attempt_id"], 20.6, marker, color=MUTED if name.startswith(("person", "did")) else ORANGE,
            markersize=9, markerfacecolor=BG if name.startswith(("person", "did")) else ORANGE,
            markeredgewidth=1.8, linestyle="none", label=None if name in seen else f"not finished: {name}")
    seen.add(name)
ax.axvline(3.5, color=MUTED, linewidth=1)
ax.text(2, 35.4, "warm-up", ha="center", fontsize=10, color=MUTED)
ax.text(12, 35.4, "learned attempts", ha="center", fontsize=10, color=MUTED)
ax.set_ylim(19.5, 36)
ax.set_xlim(0.3, 20.7)
ax.set_xticks(range(1, 21))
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
    p = np.load(RUN / "trajectories" / r["file"])["cartesian"]
    mp.plot(p[:, 0], p[:, 1], color=ORANGE, linewidth=0.8, alpha=0.45)
for r in missed:
    p = np.load(RUN / "trajectories" / r["file"])["cartesian"]
    name, marker = CAUSE.get(r["attempt_id"], SLID)
    grey = name.startswith(("person", "did"))
    mp.plot(p[:, 0], p[:, 1], color=MUTED if grey else ORANGE, linewidth=1.4)
    mp.plot(p[-1, 0], p[-1, 1], marker, color=MUTED if grey else ORANGE, markersize=9,
            markerfacecolor=BG if grey else ORANGE, markeredgewidth=1.8)
mp.annotate("start / finish", xy=(7.7, 15.8), xytext=(10.5, 13.0), fontsize=9, color=MUTED,
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
mp.annotate("first left corner:\n6 of 8 slides\nend here", xy=(8.0, 22.6), xytext=(3.0, 17.0),
            fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.8))
mp.set_aspect("equal")
mp.set_xlim(-6.5, 13.5)
mp.set_ylim(-1.5, 27.0)
mp.axis("off")
mp.set_title("where the learned attempts ended\n(thin lines = finished laps)", fontsize=10, color=MUTED)
fig.savefig("results/summary/car-bicycle-fixed-grip-4ms.png", dpi=150)
fig.savefig("results/summary/car-bicycle-fixed-grip-4ms.svg")
