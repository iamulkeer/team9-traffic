import argparse
import csv
import os
import random

from grid_env import ROOT, GridEnv
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from vec_env import SharedPolicyVecEnv

ROUTES = [
    "normal_seed45.rou.xml",
    "peak_seed45.rou.xml",
    "normal_seed46.rou.xml",
    "peak_seed46.rou.xml",
]


class ProgressLog(BaseCallback):
    """After every simulated hour: print how the agent did, add it to a csv (for the learning curve) and save the model."""

    def __init__(self, save_path, log_path):
        super().__init__()
        self.save_path, self.log_path, self.episodes = save_path, log_path, 0
        if os.path.exists(log_path):
            os.remove(log_path)  # start a fresh log for this run

    def _on_step(self):
        for info in self.locals["infos"]:
            m = info.get("episode_metrics")
            if m:
                self.episodes += 1
                print(
                    f"hour {self.episodes:3d}  {m['route']:22s} wait/car = {m['mean_waiting_time']:6.1f} s   "
                    f"unfinished = {m['unfinished']}",
                    flush=True,
                )
                new = not os.path.exists(self.log_path)
                with open(self.log_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(["hour", "route", "wait_per_car", "unfinished"])
                    w.writerow(
                        [
                            self.episodes,
                            m["route"],
                            round(m["mean_waiting_time"], 2),
                            m["unfinished"],
                        ]
                    )
                if self.episodes % 5 == 0:
                    self.model.save(self.save_path)
        return True


def evaluate(model, queue_scale):
    """Play the 4 unseen test hours (no incident) with the trained agent, no exploration."""
    results = []
    for route_name in ROUTES:
        env = GridEnv(mode="rl", queue_scale=queue_scale)
        obs, _ = env.reset(options={"route": route_name})
        done = False
        while not done:
            actions, _ = model.predict(obs, deterministic=True)
            obs, _, _, done, info = env.step(actions)
        results.append(info["episode_metrics"])
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("algo", choices=["ppo", "dqn"])
    ap.add_argument("--steps", type=int, default=300000)
    ap.add_argument(
        "--seed", type=int, default=0, help="same seed = same run, different seed = a repeat"
    )
    ap.add_argument(
        "--incident-prob",
        type=float,
        default=0.0,
        help="share of training hours that get an incident",
    )
    ap.add_argument(
        "--qscale",
        type=float,
        default=20,
        help="stopped cars that count as 'full' in the agent's view",
    )
    ap.add_argument(
        "--switch-penalty", type=float, default=0.0, help="reward lost each time a light switches"
    )
    ap.add_argument("--tag", default=None, help="name used in the saved files (default: s<seed>)")
    a = ap.parse_args()
    tag = a.tag or f"s{a.seed}"
    random.seed(a.seed)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    save_path = os.path.join(ROOT, "models", f"grid_{a.algo}_{tag}")

    env = SharedPolicyVecEnv(
        GridEnv(
            mode="rl",
            incident_prob=a.incident_prob,
            queue_scale=a.qscale,
            switch_penalty=a.switch_penalty,
        )
    )
    if a.algo == "ppo":
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=240,
            batch_size=480,
            n_epochs=6,
            learning_rate=3e-4,
            gamma=0.98,
            ent_coef=0.01,
            policy_kwargs=dict(net_arch=[64, 64]),
            seed=a.seed,
            verbose=0,
        )
    else:
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-3,
            buffer_size=200000,
            learning_starts=5000,
            batch_size=256,
            train_freq=(4, "step"),
            gradient_steps=4,
            gamma=0.98,
            target_update_interval=2000,
            exploration_fraction=0.3,
            exploration_final_eps=0.05,
            policy_kwargs=dict(net_arch=[64, 64]),
            seed=a.seed,
            verbose=0,
        )
    model.learn(
        total_timesteps=a.steps,
        callback=ProgressLog(
            save_path, os.path.join(ROOT, "results", f"trainlog_{a.algo}_{tag}.csv")
        ),
    )
    env.close()
    model.save(save_path)

    print(
        f"\n{a.algo.upper()} '{tag}' trained for {a.steps} steps (incident-prob {a.incident_prob}, qscale {a.qscale}, switch-penalty {a.switch_penalty})."
    )
    print("Test on traffic it never saw, no incident (wait per car, seconds):")
    agent = evaluate(model, a.qscale)
    base = {}
    with open(os.path.join(ROOT, "results", "baselines_grid.csv")) as f:
        for r in csv.DictReader(f):
            base[(r["route"], r["controller"])] = float(r["mean_waiting_time"])
    print("route                    fixed  longest_queue  actuated  " + a.algo)
    for m in agent:
        r = m["route"]
        print(
            f"{r:24s} {base[(r, 'fixed')]:5.1f}  {base[(r, 'longest_queue')]:13.1f}  "
            f"{base[(r, 'actuated')]:8.1f}  {m['mean_waiting_time']:5.1f}"
        )
    print("agent unfinished cars:", [m["unfinished"] for m in agent])
    with open(os.path.join(ROOT, "results", f"{a.algo}_{tag}_grid.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agent[0]))
        w.writeheader()
        w.writerows(agent)
