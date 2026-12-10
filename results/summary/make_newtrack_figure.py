import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORANGE = "#eb6834"
BLUE = "#2a78d6"
TEAL = "#0e7c66"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
BG = "#fcfcfb"
R = Path("results/newtrack")
PANELS = [
    ("speed cap 2.5 m/s", [
        ("bicycle", "car-newtrack-bicycle-25-20261210-004546", ORANGE, "o"),
        ("v11", "car-newtrack-v11-25-20261210-010805", BLUE, "s"),
        ("v11 with memory tags", "car-newtrack-v11-25-tag-20261210-011545", TEAL, "D"),
    ]),
    ("speed cap 3.5 m/s", [
        ("bicycle", "car-newtrack-bicycle-35-20261210-014014", ORANGE, "o"),
        ("v11", "car-newtrack-v11-35-20261210-014609", BLUE, "s"),
        ("v11 with memory tags", "car-newtrack-v11-35-tag-20261210-015223", TEAL, "D"),
    ]),
]

fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), facecolor=BG, sharey=True)
fig.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.25, wspace=0.08)
warm = [json.loads(line)["duration"] for line in open(R / PANELS[0][1][0][1] / "trajectories/index.jsonl")][:3]
fig.text(0.06, 0.96, "New track: the bicycle model finishes almost every lap; memory tags help v11 finish more",
         fontsize=15, weight="bold", color=INK, va="top")
fig.text(0.06, 0.905,
         f"Real car, 21 m loop, 10 December. All six runs learn from the same 3 warm-up laps at 1 m/s ({np.mean(warm):.1f} s average). "
         "Filled = finished lap, cross = left the track or stopped.\nv11 spends more than half its time below 1.2 m/s here, "
         "under the speeds it was trained on; the bicycle model has no such limit.", fontsize=10.5, color=MUTED, va="top")
for ax, (title, runs) in zip(axes, PANELS):
    ax.set_facecolor(BG)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for lane, (name, run, colour, marker) in enumerate(runs):
        rows = [json.loads(line) for line in open(R / run / "trajectories/index.jsonl")]
        learned = [r for r in rows if r["attempt_id"] > 3]
        done = [r for r in learned if r["outcome"] == "success"]
        times = [r["duration"] for r in done]
        ax.plot([r["attempt_id"] for r in done], times, marker, color=colour, markersize=7, linestyle="-", linewidth=1,
                label=f"{name}: {len(done)} of {len(learned)} finished, median {np.median(times):.1f} s")
        missed = [r["attempt_id"] for r in learned if r["outcome"] != "success"]
        ax.plot(missed, [5.6 - 0.9 * lane] * len(missed), "X", color=colour, markersize=8, linestyle="none")
    ax.axhline(np.mean(warm), color=MUTED, linestyle="--", linewidth=1)
    ax.text(21.5, np.mean(warm) + 0.3, "warm-up", fontsize=9, color=MUTED, ha="right")
    ax.set_title(title, fontsize=12, color=INK, loc="left")
    ax.set_xlabel("learned attempt", color=MUTED)
    ax.set_xlim(3.3, 21.7)
    ax.set_ylim(3.4, 23.5)
    ax.set_xticks(range(4, 22, 2))
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
axes[0].set_ylabel("lap time [s]", color=MUTED)
axes[0].text(3.5, 6.3, "not finished", fontsize=8.5, color=MUTED)
fig.savefig("results/summary/car-newtrack.png", dpi=150)
fig.savefig("results/summary/car-newtrack.svg")
