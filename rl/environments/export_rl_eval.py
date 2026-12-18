r"""Write rl_eval.csv in the team contract format (contracts/CONTRACTS.md, section 6).

    python environments\export_rl_eval.py                       (everything: about 15 minutes)
    python environments\export_rl_eval.py --seeds 45 --out results\test.csv     (quick test)

One row per (scenario, controller, test seed):
    scenario  : normal | peak | incident   (incident = normal traffic + road B1C1 slowed to 1 m/s, 20-35 min)
    controller: fixed_webster | actuated | max_pressure | dqn | ppo
    dqn / ppo : mean over the independently trained agents found in models\ (3 each)
Test seeds 45-49 were never used for training (training used 42-44).
"""

import argparse
import csv
import os
import time

import numpy as np
from grid_env import ROOT, GridEnv
from stable_baselines3 import DQN, PPO

INCIDENT = {"edge": "B1C1", "start": 1200, "end": 2100, "speed": 1.0}
SCENARIOS = {"normal": ("normal", None), "peak": ("peak", None), "incident": ("normal", INCIDENT)}
RULES = {"fixed_webster": "webster", "actuated": "actuated", "max_pressure": "max_pressure"}
AGENTS = {"ppo": (PPO, "grid_ppo"), "dqn": (DQN, "grid_dqn")}
COLUMNS = ["scenario", "controller", "seed", "avg_wait_s", "avg_queue_veh", "avg_travel_time_s",
           "throughput_veh", "episode_sim_s"]  # fmt: skip


def play(mode, route, incident, model=None):
    env = GridEnv(mode=mode)
    obs, _ = env.reset(options={"route": route, "incident": incident})
    done = False
    while not done:
        actions = model.predict(obs, deterministic=True)[0] if model is not None else None
        obs, _, _, done, info = env.step(actions)
    m = info["episode_metrics"]
    return [m["mean_waiting_time"], m["mean_stopped"], m["mean_travel_time"], m["finished"]]


def load_agents(algo):
    cls, prefix = AGENTS[algo]
    names = [prefix, f"{prefix}_s1", f"{prefix}_s2"]
    paths = [os.path.join(ROOT, "models", n + ".zip") for n in names]
    return [cls.load(p, device="cpu") for p in paths if os.path.exists(p)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[45, 46, 47, 48, 49])
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--controllers", nargs="+", default=[*RULES, "dqn", "ppo"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "rl_eval.csv"))
    ap.add_argument(
        "--append", action="store_true", help="add to an existing file (to run in pieces)"
    )
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    new_file = not (a.append and os.path.exists(a.out))
    agents = {name: load_agents(name) for name in a.controllers if name in AGENTS}
    for name, found in agents.items():
        print(f"{name}: {len(found)} trained agents found")
    start = time.time()
    with open(a.out, "w" if new_file else "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(COLUMNS)
        for scenario in a.scenarios:
            traffic, incident = SCENARIOS[scenario]
            for controller in a.controllers:
                for seed in a.seeds:
                    route = f"{traffic}_seed{seed}.rou.xml"
                    if controller in RULES:
                        values = play(RULES[controller], route, incident)
                    else:  # a learned controller: average over the trained agents
                        values = np.mean(
                            [play("rl", route, incident, m) for m in agents[controller]], axis=0
                        )
                    wait, queue, travel, done = values
                    writer.writerow([scenario, controller, seed, round(wait, 2), round(queue, 2),
                                     round(travel, 2), round(done), 3600])  # fmt: skip
                    f.flush()
                    print(
                        f"{scenario:8s} {controller:13s} seed {seed}: wait {wait:6.1f} s  "
                        f"({time.time() - start:.0f} s elapsed)",
                        flush=True,
                    )
    print("written:", a.out)
