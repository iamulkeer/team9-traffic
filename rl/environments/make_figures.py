import csv
import glob
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results")
FIGURES = os.path.join(RESULTS, "figures")
os.makedirs(FIGURES, exist_ok=True)
ROUTES = [
    "normal_seed45.rou.xml",
    "peak_seed45.rou.xml",
    "normal_seed46.rou.xml",
    "peak_seed46.rou.xml",
]
NAMES = [
    "normal\n(seed 45)",
    "peak\n(seed 45)",
    "normal\n(seed 46)",
    "peak\n(seed 46)",
    "average\nof the 4",
]

# ---------------------------------------------------------------- read the results
base = {}
for r in csv.DictReader(open(os.path.join(RESULTS, "baselines_grid.csv"))):
    base[(r["controller"], r["route"])] = float(r["mean_waiting_time"])

agents = {}  # algo -> list of runs, each run = {route: wait}
for algo in ["ppo", "dqn"]:
    files = sorted(glob.glob(os.path.join(RESULTS, f"{algo}_s*_grid.csv")))
    if files:
        agents[algo] = [
            {r["route"]: float(r["mean_waiting_time"]) for r in csv.DictReader(open(f))}
            for f in files
        ]

# ---------------------------------------------------------------- figure 1: waiting time per car
bars = []  # (label, colour, means, stds)
for ctrl, label, colour in [
    ("fixed", "fixed-time", "#9e9e9e"),
    ("longest_queue", "longest queue", "#e0a030"),
    ("actuated", "actuated (SUMO)", "#4c9be8"),
]:
    vals = [base[(ctrl, r)] for r in ROUTES]
    bars.append((label, colour, vals + [np.mean(vals)], [0] * 5))
for algo, label, colour in [("ppo", "PPO", "#2e9e5b"), ("dqn", "DQN", "#8e5bd0")]:
    if algo in agents:
        runs = agents[algo]
        means = [np.mean([run[r] for run in runs]) for r in ROUTES]
        stds = [np.std([run[r] for run in runs]) for r in ROUTES]
        avg_runs = [np.mean([run[r] for r in ROUTES]) for run in runs]
        bars.append(
            (
                f"{label} (mean of {len(runs)} runs)",
                colour,
                means + [np.mean(avg_runs)],
                stds + [np.std(avg_runs)],
            )
        )

fig, ax = plt.subplots(figsize=(11, 5.5))
width = 0.8 / len(bars)
x = np.arange(len(NAMES))
for i, (label, colour, means, stds) in enumerate(bars):
    pos = x - 0.4 + width * (i + 0.5)
    ax.bar(
        pos, means, width, label=label, color=colour, yerr=stds if any(stds) else None, capsize=3
    )
    for px, m in zip(pos, means, strict=False):
        ax.text(px, m + 1.5, f"{m:.0f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels(NAMES)
ax.set_ylabel("average waiting time per car (seconds)")
ax.set_title(
    "4x4 grid, 12 traffic lights: waiting time on traffic never seen in training (lower is better)"
)
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, "wait_per_car.png"), dpi=160)
print("saved", os.path.join(FIGURES, "wait_per_car.png"))

# ---------------------------------------------------------------- figure 2: learning curves (needs trainlog_*.csv)
logs = sorted(glob.glob(os.path.join(RESULTS, "trainlog_*.csv")))
if logs:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
    colours = {"ppo": "#2e9e5b", "dqn": "#8e5bd0"}
    for path in logs:
        algo = os.path.basename(path).split("_")[1]
        rows = list(csv.DictReader(open(path)))
        for ax, kind in zip(axes, ["normal", "peak"], strict=False):
            pts = [
                (int(r["hour"]), float(r["wait_per_car"]))
                for r in rows
                if r["route"].startswith(kind)
            ]
            if pts:
                ax.plot(
                    *zip(*pts, strict=False),
                    marker="o",
                    ms=3,
                    lw=1,
                    alpha=0.7,
                    color=colours.get(algo, "k"),
                    label=os.path.basename(path)[9:-4],
                )
    for ax, kind in zip(axes, ["normal", "peak"], strict=False):
        ax.set_title(f"training hours with {kind} traffic")
        ax.set_xlabel("simulated hour of training")
        ax.set_ylabel("waiting time per car (seconds)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Learning curves: the agent improves as it practises (lower is better)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "learning_curves.png"), dpi=160)
    print("saved", os.path.join(FIGURES, "learning_curves.png"))
else:
    print(
        "no trainlog_*.csv yet - run a training with the new train_grid.py to get learning curves"
    )
