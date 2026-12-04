import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED, GRID, BG = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BRANCH = "origin/demo-spielberg-results"


def attempts(path):
    path = Path(path) / "trajectories" / "index.jsonl"
    if path.exists():
        lines = path.read_text().splitlines()
    else:
        lines = subprocess.run(["git", "show", f"{BRANCH}:{path}"], capture_output=True, text=True, check=True).stdout.splitlines()
    rows = [json.loads(line) for line in lines]
    return {r["attempt_id"]: (r["duration"] if r["outcome"] == "success" else None) for r in rows}


def after(runs, first):
    done = 0
    total = 0
    for run in runs:
        a = attempts(run)
        ids = [i for i in a if i >= first]
        total += len(ids)
        done += sum(a[i] is not None for i in ids)
    return done, total


def slowdown(run, before, first):
    a = attempts(run)
    pre = [a[i] for i in before if a.get(i)]
    post = [a[i] for i in a if i >= first and a[i]]
    return 100 * (np.median(post) / np.mean(pre) - 1)


L = "results/dryrun/"
S = "results/Spielberg/"
panels = [
    ("Spielberg, 10 m/s cap (simulator)", [
        ("Patch\n30 m, grip 0.6", [S + "sp-v11-patch-s1", S + "sp-v11-patch-s2"], [S + "demo-final-bicycle-laps-patch-s1", S + "sp-bicycle-patch-s2"], 9),
        ("Grip drop\nto 0.7", [S + "sp-v11-gripdrop-s1", S + "sp-v11-gripdrop-s2"], [S + "demo-final-bicycle-laps-gripdrop-s1", S + "sp-bicycle-gripdrop-s2"], 9),
        ("No change", [S + "sp-v11-none-s1", S + "sp-v11-none-s2"], [S + "demo-final-bicycle-laps-none-s1", S + "sp-bicycle-none-s2"], 9),
    ]),
    ("Levine, simulator matched to the car", [
        ("Patch\n6 m, grip 0.6", [L + "car-v11-patch06", L + "car-v11-patch062"], [L + "car-bike-patch06b", L + "car-bike-patch062"], 9),
        ("Grip drop\nto 0.7", [L + "car-v11-grip07c", L + "car-v11-grip07c2"], [L + "car-bike-grip07c", L + "car-bike-grip07c2"], 9),
        ("No change", [L + "car-v11-steerslip", L + "car-v11-steerslip2"], [L + "car-bike-steerslip"], 4),
    ]),
]
drops = [
    ("Spielberg", [S + "sp-v11-gripdrop-s1", S + "sp-v11-gripdrop-s2"], [S + "demo-final-bicycle-laps-gripdrop-s1", S + "sp-bicycle-gripdrop-s2"], (6, 7, 8)),
    ("Levine", [L + "car-v11-grip07c", L + "car-v11-grip07c2"], [L + "car-bike-grip07c", L + "car-bike-grip07c2"], (6, 7, 8)),
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), facecolor=BG, gridspec_kw={"width_ratios": [1, 1, 0.62]})
fig.subplots_adjust(left=0.045, right=0.985, top=0.72, bottom=0.2, wspace=0.28)
fig.text(0.045, 0.955, "After a grip change, the world model v11 keeps driving; the bicycle model crashes or slows down",
         fontsize=17, weight="bold", color=INK, va="top")
fig.text(0.045, 0.9, "Same planner, only the motion model differs. Change after 8 finished laps; the planner is not told. Two runs per model and condition\n"
         "(one bicycle run for Levine, no change). Exception: the short Levine patch, 0.7 s of driving, where v11 does worse.", fontsize=11, color=MUTED, va="top")


def dress(ax, title, subtitle):
    ax.set_facecolor(BG)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.tick_params(labelsize=9.5, colors=MUTED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_title(title, loc="left", fontsize=12.5, color=INK, weight="bold", pad=24)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9.5, color=MUTED)


table = []
for ax, (title, groups) in zip(axes[:2], panels):
    for k, (name, v11, bike, first) in enumerate(groups):
        for dx, runs, colour, model in ((-0.19, v11, BLUE, "v11"), (0.19, bike, ORANGE, "bicycle")):
            done, total = after(runs, first)
            share = 100 * done / total
            ax.bar(k + dx, share, 0.36, color=colour)
            ax.text(k + dx, share + 1.5, f"{done}/{total}", ha="center", fontsize=9.5, color=INK)
            table.append((title.split(",")[0], name.replace("\n", " "), model, done, total))
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    dress(ax, title, "Laps finished after the change (no change: from the same attempt on) [%]")
fig.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
           ["world model v11", "bicycle model"], fontsize=11, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))

ax = axes[2]
for k, (name, v11, bike, before) in enumerate(drops):
    for dx, runs, colour in ((-0.19, v11, BLUE), (0.19, bike, ORANGE)):
        values = [slowdown(run, before, 9) for run in runs]
        ax.bar(k + dx, np.mean(values), 0.36, color=colour)
        ax.plot([k + dx] * len(values), values, "o", color=INK, markersize=4, zorder=3)
        ax.text(k + dx, max(max(values), np.mean(values)) + 0.8, f"{np.mean(values):+.0f}%", ha="center", fontsize=9.5, color=INK)
        table.append((name, "grip drop slowdown %", "v11" if colour == BLUE else "bicycle", round(float(np.mean(values)), 1), [round(float(v), 1) for v in values]))
ax.axhline(5, color=MUTED, linestyle="--", linewidth=1.2)
ax.text(1.45, 5.4, "5%", fontsize=9, color=MUTED, ha="right")
ax.set_xticks(range(len(drops)), [d[0] for d in drops])
ax.set_ylim(-3, 22)
dress(ax, "Lap time after the grip drop", "Finished laps vs before [%]; dots = runs")

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/summary/v11-vs-bicycle-changes")
fig.savefig(str(out) + ".png", dpi=150)
fig.savefig(str(out) + ".svg")
for row in table:
    print(row)
