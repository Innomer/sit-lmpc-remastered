import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED, GRID, BG = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
here = Path(__file__).parent
runs = [("car-levine-bicycle-centre-20261129-011758", "29 Nov 01:17\nlearned laps"),
        ("car-levine-bicycle-centre-20261129-005457", "29 Nov 00:54\ncentre-line warm-up"),
        ("car-levine-bicycle-centre-20261129-002314", "29 Nov 00:23\njerky steering"),
        ("car-levine-bicycle-varied-20261128-211554", "28 Nov 21:15"),
        ("car-levine-bicycle-varied-20261129-000751", "29 Nov 00:07")]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), facecolor=BG)
fig.subplots_adjust(left=0.05, right=0.985, top=0.72, bottom=0.22, wspace=0.18)
fig.text(0.05, 0.955, "On the real car, v11 predicts about as well as the bicycle model, and better in the worst cases",
         fontsize=16, weight="bold", color=INK, va="top")
fig.text(0.05, 0.895, "Car recordings of 28-29 Nov (Levine, 1.5-3 m/s). Both models start from the same measured state and get the commands the car\n"
         "received (acting 0.2 s after sending). Truth: the particle filter's position at the later time. Bars: median; lines: worst 10% (90th percentile).",
         fontsize=10.5, color=MUTED, va="top")
for ax, horizon in zip(axes, ("1.0s", "1.5s")):
    for k, (name, label) in enumerate(runs):
        on = json.loads((here / f"{name}-on.json").read_text())
        e = on["errors"]
        for dx, key, colour in ((-0.19, "v11", BLUE), (0.19, "bicycle", ORANGE)):
            median, p90 = e[f"{key}_{horizon}"]["position_m"]
            ax.bar(k + dx, 100 * median, 0.36, color=colour)
            edge = k + dx + (0.13 if dx > 0 else -0.13)
            ax.plot([edge] * 2, [100 * median, 100 * p90], color=colour, linewidth=2)
            ax.plot(edge, 100 * p90, "_", color=colour, markersize=10, markeredgewidth=2)
            ax.text(k + dx - (0.03 if dx < 0 else -0.03), 100 * median + 2, f"{100 * median:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.text(k, -0.2, f"{on['starts']} starts", transform=ax.get_xaxis_transform(), ha="center", fontsize=8.5, color=MUTED)
    ax.set_xticks(range(len(runs)), [r[1] for r in runs], fontsize=9)
    ax.set_facecolor(BG)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.tick_params(colors=MUTED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_title(f"{horizon[:-1]} s ahead", loc="left", fontsize=12.5, weight="bold", color=INK, pad=22)
    ax.text(0, 1.02, "Position error [cm]", transform=ax.transAxes, fontsize=9.5, color=MUTED)
fig.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
           ["world model v11 (correction on from 1 m/s)", "bicycle model"], fontsize=10.5, frameon=False, loc="lower center", ncol=2)
fig.savefig(here / "v11-vs-bicycle-real-car.png", dpi=150)
fig.savefig(here / "v11-vs-bicycle-real-car.svg")
