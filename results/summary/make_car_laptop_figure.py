import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
BG = "#fcfcfb"
R = Path("results/levine_self_straight")
runs = [
    ("bicycle model", R / "car-levine-bicycle-laptop-20261208-190048", 10, ORANGE),
    ("world model v11", R / "car-levine-v11-laptop-20261208-195921", 4, BLUE),
]
fig, ax = plt.subplots(figsize=(11, 6.4), facecolor=BG)
fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.24)
fig.text(0.08, 0.95, "Real car: v11 drove steadier laps than the bicycle model",
         fontsize=15, weight="bold", color=INK, va="top")
fig.text(0.08, 0.89, "Levine, 8 December, speed cap 2.5 m/s. Hollow = warm-up laps (path following), filled = learned laps; x = did not finish.\n"
         "Few laps (3 and 4 finished), so read the spread more than the median.", fontsize=10.5, color=MUTED, va="top")
ax.set_facecolor(BG)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
for name, run, first, colour in runs:
    rows = [json.loads(line) for line in open(run / "trajectories/index.jsonl")]
    warm = [r["duration"] for r in rows if r["attempt_id"] <= 3 and r["outcome"] == "success"]
    rows = [r for r in rows if r["attempt_id"] >= first]
    n = list(range(1, len(rows) + 1))
    done = [(i, r["duration"]) for i, r in zip(n, rows) if r["outcome"] == "success"]
    miss = [i for i, r in zip(n, rows) if r["outcome"] != "success"]
    times = [t for _, t in done]
    gain = 100 * (1 - np.median(times) / np.mean(warm))
    label = (f"{name}: warm-up {np.mean(warm):.1f} s average | learned {len(done)} of {len(rows)} finished, "
             f"median {np.median(times):.1f} s ({gain:.0f}% faster than its warm-up), spread {max(times) - min(times):.1f} s")
    ax.plot([-2, -1, 0], warm, "--o", color=colour, linewidth=1.2, markersize=6, markerfacecolor=BG, markeredgewidth=1.8)
    ax.plot([i for i, _ in done], times, "-o", color=colour, linewidth=2, markersize=6, label=label)
    ax.plot(miss, [24.4] * len(miss), "x", color=colour, markersize=9, markeredgewidth=2)
    ax.axhline(np.mean(warm), color=colour, linestyle=":", linewidth=1, alpha=0.7)
ax.axvline(0.5, color=MUTED, linewidth=1)
ax.text(-1, 33.6, "warm-up laps", ha="center", fontsize=10, color=MUTED)
ax.text(3.5, 33.6, "learned laps", ha="center", fontsize=10, color=MUTED)
ax.set_ylim(24, 34.2)
ax.set_xlabel("attempt (W = warm-up lap)", color=MUTED)
ax.set_ylabel("lap time [s]", color=MUTED)
ax.set_xticks(list(range(-2, 7)), ["W1", "W2", "W3"] + [str(i) for i in range(1, 7)])
ax.tick_params(colors=MUTED)
fig.legend(frameon=False, fontsize=10, loc="lower center", ncol=1, bbox_to_anchor=(0.5, 0.0))
fig.savefig("results/summary/car-laptop-v11-vs-bicycle.png", dpi=150)
fig.savefig("results/summary/car-laptop-v11-vs-bicycle.svg")
