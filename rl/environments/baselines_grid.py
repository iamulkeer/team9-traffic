import csv
import os

from grid_env import ROOT, GridEnv

ROUTES = [
    "normal_seed45.rou.xml",
    "peak_seed45.rou.xml",
    "normal_seed46.rou.xml",
    "peak_seed46.rou.xml",
]
MODES = ["fixed", "longest_queue", "actuated"]


def run_hour(mode, route_name):
    env = GridEnv(mode=mode)
    env.reset(options={"route": route_name})
    done = False
    while not done:
        _, _, _, done, info = env.step()
    return info["episode_metrics"]


if __name__ == "__main__":
    rows = []
    print(
        "route                    controller      wait/car (s)  travel (s)  stopped (grid)  finished  unfinished"
    )
    for route_name in ROUTES:
        for mode in MODES:
            m = run_hour(mode, route_name)
            m["controller"] = mode
            rows.append(m)
            print(
                f"{route_name:24s} {mode:14s} {m['mean_waiting_time']:11.1f} {m['mean_travel_time']:11.1f} "
                f"{m['mean_stopped']:14.1f} {m['finished']:9d} {m['unfinished']:11d}"
            )
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "baselines_grid.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved results/baselines_grid.csv")
