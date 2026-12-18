import csv
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results")
ROUTES = [
    "normal_seed45.rou.xml",
    "peak_seed45.rou.xml",
    "normal_seed46.rou.xml",
    "peak_seed46.rou.xml",
]

# baselines: one number per route (they do not change between runs)
base = {}
for r in csv.DictReader(open(os.path.join(RESULTS, "baselines_grid.csv"))):
    base[(r["controller"], r["route"])] = float(r["mean_waiting_time"])

# agents: one file per training run, e.g. ppo_s0_grid.csv, ppo_s1_grid.csv ...
agents = {}
for algo in ["ppo", "dqn"]:
    files = sorted(glob.glob(os.path.join(RESULTS, f"{algo}_s*_grid.csv")))
    if files:
        agents[algo] = [
            {r["route"]: float(r["mean_waiting_time"]) for r in csv.DictReader(open(f))}
            for f in files
        ]

head = f"{'route':24s} {'fixed':>7s} {'longest_q':>9s} {'actuated':>9s}"
for algo, runs in agents.items():
    head += f" {algo + ' (n=' + str(len(runs)) + ')':>16s}"
print("Waiting time per car in seconds (mean +- std over training runs)")
print(head)
for route in ROUTES + ["AVERAGE"]:
    if route == "AVERAGE":
        vals = {
            c: np.mean([base[(c, r)] for r in ROUTES])
            for c in ["fixed", "longest_queue", "actuated"]
        }
    else:
        vals = {c: base[(c, route)] for c in ["fixed", "longest_queue", "actuated"]}
    line = f"{route:24s} {vals['fixed']:7.1f} {vals['longest_queue']:9.1f} {vals['actuated']:9.1f}"
    for _algo, runs in agents.items():
        if route == "AVERAGE":
            per_run = [np.mean([run[r] for r in ROUTES]) for run in runs]
        else:
            per_run = [run[route] for run in runs]
        line += f" {np.mean(per_run):9.1f} ± {np.std(per_run):4.1f}"
    print(line)
