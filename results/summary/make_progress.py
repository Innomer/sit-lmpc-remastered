import json
import subprocess
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sit_lmpc.track.track import Track
from sit_lmpc.track.resources import map_path

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREY = "#a3a29d"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
BG = "#fcfcfb"
BRANCH = "origin/demo-spielberg-results"
OUT = Path("results/summary")
L = "results/dryrun/"
S = "results/Spielberg/"

MODELS = [
    ("bicycle", "bicycle model", ORANGE),
    ("v11old", "v11, Nov (correction from 3 m/s)", GREY),
    ("v11new", "v11, Dec (correction from 1 m/s)", BLUE),
]

RUNS = {
    ("Spielberg", "patch"): {
        "bicycle": [S + "demo-final-bicycle-laps-patch-s1", S + "sp-bicycle-patch-s2"],
        "v11old": [S + "sp-v11-patch-s1", S + "sp-v11-patch-s2"],
        "v11new": [S + "sp-v11on-patch-s1", S + "sp-v11on-patch-s2"],
    },
    ("Spielberg", "grip drop"): {
        "bicycle": [S + "demo-final-bicycle-laps-gripdrop-s1", S + "sp-bicycle-gripdrop-s2"],
        "v11old": [S + "sp-v11-gripdrop-s1", S + "sp-v11-gripdrop-s2"],
        "v11new": [S + "sp-v11on-gripdrop-s1", S + "sp-v11on-gripdrop-s2"],
    },
    ("Spielberg", "no change"): {
        "bicycle": [S + "demo-final-bicycle-laps-none-s1", S + "sp-bicycle-none-s2"],
        "v11old": [S + "sp-v11-none-s1", S + "sp-v11-none-s2"],
        "v11new": [S + "sp-v11on-none-s1", S + "sp-v11on-none-s2"],
    },
    ("Levine", "patch"): {
        "bicycle": [L + "car-bike-patch06b", L + "car-bike-patch062"],
        "v11old": [L + "car-v11-patch06", L + "car-v11-patch062"],
        "v11new": [L + "car-v11-patch06on", L + "car-v11-patch06on2"],
    },
    ("Levine", "grip drop"): {
        "bicycle": [L + "car-bike-grip07c", L + "car-bike-grip07c2"],
        "v11old": [L + "car-v11-grip07c", L + "car-v11-grip07c2"],
        "v11new": [L + "car-v11-grip07on", L + "car-v11-grip07on2"],
    },
    ("Levine", "no change"): {
        "bicycle": [L + "car-bike-steerslip"],
        "v11old": [L + "car-v11-steerslip", L + "car-v11-steerslip2"],
        "v11new": [L + "car-v11-noneon", L + "car-v11-noneon2"],
    },
}
CHANGE_LAP = {"Spielberg": 8, "Levine": 8}
NO_CHANGE_LAP = {"Spielberg": 8, "Levine": 3}
LENGTH = {
    "Spielberg": float(Track.from_track_path(Path(map_path("Spielberg"))).s_frame_max),
    "Levine": float(Track.from_track_path(Path(map_path("tracks/levine_sim/levine_sim"))).s_frame_max),
}


def index_rows(run):
    path = Path(run) / "trajectories" / "index.jsonl"
    if path.exists():
        lines = path.read_text().splitlines()
    else:
        lines = subprocess.run(["git", "show", f"{BRANCH}:{path}"], capture_output=True, text=True, check=True).stdout.splitlines()
    return [json.loads(line) for line in lines]


def hard_hits(run, row):
    path = Path(run) / "trajectories" / row["file"]
    if not path.exists():
        return 0
    x = np.load(path, allow_pickle=True)["cartesian"]
    hit = np.flatnonzero(np.diff(x[:, 3]) < -1.3)
    count = 0
    for k in range(len(hit)):
        if k == 0 or hit[k] - hit[k - 1] > 5:
            count += 1
    return count


def run_stats(track, condition, run):
    rows = index_rows(run)
    change_lap = NO_CHANGE_LAP[track] if condition == "no change" else CHANGE_LAP[track]
    first = None
    count = 0
    before = []
    for r in rows:
        if r["outcome"] == "success" and first is None:
            count += 1
            if count > change_lap - 3:
                before.append(r["duration"])
            if count == change_lap:
                first = r["attempt_id"] + 1
    base = float(np.median(before))
    times = []
    clean = []
    crashes = 0
    hits = 0
    for r in rows:
        ok = r["outcome"] == "success"
        n = hard_hits(run, r) if (ok and track == "Levine") else 0
        if r["attempt_id"] >= first:
            crashes += 0 if ok else 1
            hits += n
        times.append((r["attempt_id"], r["duration"] if ok else None))
        clean.append(ok and n == 0)
    after = [t for i, t in times if i >= first]
    done = [t for t in after if t is not None]
    recover = None
    for k in range(len(after)):
        if after[k] is not None and after[k] <= 1.05 * base:
            recover = k + 1
            break
    held = 0.0
    for k in range(len(times) - 4):
        window = times[k:k + 5]
        if all(t is not None for _, t in window) and all(clean[k:k + 5]):
            held = max(held, LENGTH[track] / max(t for _, t in window))
    return {
        "times": times,
        "first": first,
        "base": base,
        "after_total": len(after),
        "after_done": len(done),
        "after_median": float(np.median(done)) if done else float("nan"),
        "crashes": crashes,
        "hits": hits,
        "recover": recover,
        "held": held,
    }


STATS = {}
for key in RUNS:
    for model in RUNS[key]:
        STATS[key + (model,)] = [run_stats(key[0], key[1], run) for run in RUNS[key][model]]


def dress(ax, title, subtitle=None):
    ax.set_facecolor(BG)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.tick_params(labelsize=9.5, colors=MUTED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_title(title, loc="left", fontsize=12, color=INK, weight="bold", pad=20 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.025, subtitle, transform=ax.transAxes, fontsize=9, color=MUTED)


def legend(fig, y=0.0):
    handles = []
    for _, _, colour in MODELS:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=colour))
    fig.legend(handles, [m[1] for m in MODELS], fontsize=11, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, y))


def figure_finished():
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), facecolor=BG)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.74, bottom=0.2, wspace=0.18)
    fig.text(0.05, 0.955, "Progress: laps finished after a grip change, bicycle vs v11 in November vs v11 now",
             fontsize=17, weight="bold", color=INK, va="top")
    fig.text(0.05, 0.895, "Same planner, only the motion model differs. Change after 8 finished laps; the planner is not told. Two runs each\n"
             "(one bicycle run for Levine, no change). Levine no change counts from lap 4, Spielberg from lap 9.",
             fontsize=11, color=MUTED, va="top")
    conditions = ["patch", "grip drop", "no change"]
    names = {"Spielberg": ["Patch\n30 m, grip 0.6", "Grip drop\nto 0.7", "No change"],
             "Levine": ["Patch\n6 m, grip 0.6", "Grip drop\nto 0.7", "No change"]}
    for ax, track in zip(axes, ["Spielberg", "Levine"]):
        for k, condition in enumerate(conditions):
            for j, (model, _, colour) in enumerate(MODELS):
                runs = STATS[(track, condition, model)]
                done = sum(r["after_done"] for r in runs)
                total = sum(r["after_total"] for r in runs)
                x = k + (j - 1) * 0.27
                ax.bar(x, 100 * done / total, 0.25, color=colour)
                ax.text(x, 100 * done / total + 1.5, f"{done}/{total}", ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(3), names[track])
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        sub = "10 m/s cap, lockstep simulator" if track == "Spielberg" else "simulator matched to the car, 5 m/s cap"
        dress(ax, f"{track}, {sub}", "Laps finished after the change [%]")
    legend(fig)
    save(fig, "progress-laps-finished-dec")


def figure_lap_times():
    keys = [("Spielberg", "patch"), ("Spielberg", "grip drop"), ("Spielberg", "no change"),
            ("Levine", "patch"), ("Levine", "grip drop"), ("Levine", "no change")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor=BG)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.83, bottom=0.1, wspace=0.18, hspace=0.42)
    fig.text(0.05, 0.975, "Lap time per lap, every run", fontsize=17, weight="bold", color=INK, va="top")
    fig.text(0.05, 0.94, "Lines = finished laps of each run; x at the top = an attempt that ended at a wall. "
             "Dashed line = the change (after 8 finished laps).", fontsize=11, color=MUTED, va="top")
    for ax, key in zip(axes.flat, keys):
        top = 0
        low = 1e9
        for model, _, colour in MODELS:
            for r in STATS[key + (model,)]:
                ids = [i for i, t in r["times"] if t is not None]
                ts = [t for i, t in r["times"] if t is not None]
                top = max(top, max(ts))
                low = min(low, min(ts))
        span = top - low
        for model, _, colour in MODELS:
            for n, r in enumerate(STATS[key + (model,)]):
                ids = [i for i, t in r["times"] if t is not None]
                ts = [t for i, t in r["times"] if t is not None]
                ax.plot(ids, ts, "-o", color=colour, linewidth=2 if model == "v11new" else 1.4,
                        markersize=3, alpha=1 if n == 0 else 0.6, zorder=3 if model == "v11new" else 2)
                bad = [i for i, t in r["times"] if t is None]
                ax.plot(bad, [top + span * (0.1 + 0.07 * MODELS.index((model, _, colour)))] * len(bad), "x",
                        color=colour, markersize=6, markeredgewidth=1.8)
        if key[1] != "no change":
            ax.axvline(STATS[key + ("v11new",)][0]["first"] - 0.5, color=MUTED, linestyle="--", linewidth=1.1)
        ax.set_ylim(low - span * 0.08, top + span * 0.35)
        ax.set_xlabel("attempt", fontsize=9.5, color=MUTED)
        dress(ax, f"{key[0]}, {key[1]}", "lap time [s]")
    legend(fig)
    save(fig, "progress-lap-times-dec")


def figure_measures():
    keys = [("Spielberg", "patch"), ("Spielberg", "grip drop"), ("Levine", "patch"), ("Levine", "grip drop")]
    labels = ["Spielberg\npatch", "Spielberg\ngrip drop", "Levine\npatch", "Levine\ngrip drop"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), facecolor=BG)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.74, bottom=0.22, wspace=0.22)
    fig.text(0.05, 0.955, "Success measures after a grip change", fontsize=17, weight="bold", color=INK, va="top")
    fig.text(0.05, 0.895, "Bars = mean of the runs, dots = each run. Wall contacts = attempts ending at a wall plus hard hits on finished laps\n"
             "(speed drop > 1.3 m/s in 0.1 s, Levine only). Recover = first finished lap within 5% of the 3 laps before the change.",
             fontsize=11, color=MUTED, va="top")
    panels = [
        ("Wall contacts after the change", "count per run", lambda r: r["crashes"] + r["hits"], None),
        ("Laps to recover (within 5%)", "attempts after the change; 'never' at the top", lambda r: r["recover"], 17),
        ("Speed held for 5 clean laps in a row", "lap length / slowest of the 5 laps [m/s]", lambda r: r["held"], None),
    ]
    for ax, (title, sub, value, never) in zip(axes, panels):
        tallest = 0
        for k, key in enumerate(keys):
            for j, (model, _, colour) in enumerate(MODELS):
                runs = STATS[key + (model,)]
                values = []
                for r in runs:
                    v = value(r)
                    values.append(never + 1 if v is None else v)
                tallest = max(tallest, max(values))
                x = k + (j - 1) * 0.27
                ax.bar(x, np.mean(values), 0.25, color=colour)
                ax.plot([x] * len(values), values, "o", color=INK, markersize=3.5, zorder=3)
        if never:
            ax.axhline(never + 1, color=MUTED, linestyle=":", linewidth=1)
            ax.text(3.45, never + 1.3, "never", fontsize=8.5, color=MUTED, ha="right")
            ax.set_ylim(0, never + 3)
        else:
            ax.set_ylim(0, tallest * 1.15 + 0.5)
        ax.set_xticks(range(4), labels)
        dress(ax, title, sub)
    legend(fig)
    save(fig, "progress-success-measures-dec")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150)
    fig.savefig(OUT / f"{name}.svg")


def table():
    lines = ["| Track | Change | Model | Runs | Laps finished after change | Median lap after [s] | Wall contacts | Laps to recover | Speed held 5 laps [m/s] |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key in RUNS:
        for model, name, _ in MODELS:
            runs = STATS[key + (model,)]
            lines.append("| " + " | ".join([
                key[0], key[1], name, str(len(runs)),
                " / ".join(f"{r['after_done']} of {r['after_total']}" for r in runs),
                " / ".join(f"{r['after_median']:.1f}" for r in runs),
                " / ".join(str(r["crashes"] + r["hits"]) for r in runs),
                " / ".join("never" if r["recover"] is None else str(r["recover"]) for r in runs) if key[1] != "no change" else "-",
                " / ".join(f"{r['held']:.2f}" for r in runs),
            ]) + " |")
    text = "\n".join(lines)
    (OUT / "progress-table-dec.md").write_text(text + "\n")
    print(text)


figure_finished()
figure_lap_times()
figure_measures()
table()
