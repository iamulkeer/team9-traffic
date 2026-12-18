import argparse
import time

from grid_env import GridEnv
from stable_baselines3 import DQN, PPO

ROUTES = [
    "normal_seed45.rou.xml",
    "peak_seed45.rou.xml",
    "normal_seed46.rou.xml",
    "peak_seed46.rou.xml",
]  # each one with an incident
INCIDENT = {
    "edge": "B1C1",
    "start": 1200,
    "end": 2100,
    "speed": 1.0,
}  # road B1->C1 crawls from 20 to 35 min


def play(name, mode, route_name, model=None, qscale=20):
    start = time.time()
    env = GridEnv(mode="rl" if model else mode, queue_scale=qscale)
    obs, _ = env.reset(options={"route": route_name, "incident": INCIDENT})
    done = False
    while not done:
        actions = model.predict(obs, deterministic=True)[0] if model else None
        obs, _, _, done, info = env.step(actions)
    m = info["episode_metrics"]
    print(
        f"  {name:14s} on {route_name:22s}: wait/car {m['mean_waiting_time']:6.1f} s, "
        f"finished {m['finished']}, unfinished {m['unfinished']}  ({time.time() - start:.0f} s)",
        flush=True,
    )
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        action="append",
        default=[],
        help="NAME:FILE:QSCALE, e.g. ppo_old:models/grid_ppo.zip:20  or  ppo_v2:models/grid_ppo_v2.zip:40",
    )
    a = ap.parse_args()

    controllers = [
        ("fixed", "fixed", None, 20),
        ("longest_queue", "longest_queue", None, 20),
        ("actuated", "actuated", None, 20),
    ]
    for spec in a.model:
        name, path, qscale = spec.split(":")
        cls = DQN if "dqn" in name.lower() else PPO
        controllers.append((name, "rl", cls.load(path, device="cpu"), float(qscale)))

    table = []
    for route_name in ROUTES:
        cells = []
        for name, mode, model, qscale in controllers:
            m = play(name, mode, route_name, model, qscale)
            cells.append(f"{m['mean_waiting_time']:6.1f} ({m['unfinished']:3d})")
        table.append((route_name, cells))
    print(
        "\nIncident on road B1C1 - never used in training. Wait per car in seconds (cars unfinished)"
    )
    print("route                    " + "".join(f"{name:>16s}" for name, _, _, _ in controllers))
    for route_name, cells in table:
        print(f"{route_name:24s}" + "".join(f"{c:>16s}" for c in cells))
