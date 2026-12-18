import sys

from b1_env import B1Env
from baselines_b1 import run
from stable_baselines3 import DQN, PPO


def average_stopped(model, route_name):
    """Run one hour with the trained agent (no exploration) and return the average stopped cars."""
    env = B1Env()
    obs, _ = env.reset(options={"route": route_name})
    stopped, done = [], False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, _, done, info = env.step(int(action))
        stopped.append(info["stopped"])
    env.close()
    return sum(stopped) / len(stopped)


if __name__ == "__main__":
    algo = sys.argv[1] if len(sys.argv) > 1 else "ppo"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
    env = B1Env()  # trains on seeds 42-44, normal and peak
    if algo == "dqn":
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-3,
            learning_starts=1000,
            target_update_interval=500,
            exploration_fraction=0.3,
            exploration_final_eps=0.05,
            verbose=0,
        )
    else:
        model = PPO("MlpPolicy", env, verbose=0)
    model.learn(total_timesteps=steps)
    env.close()
    model.save(f"b1_{algo}")

    print(
        f"\n{algo.upper()} trained for {steps} steps. Test on traffic it never saw (seeds 45, 46):"
    )
    print("route                    fixed  longest_queue  " + algo)
    for route_name in [
        "normal_seed45.rou.xml",
        "peak_seed45.rou.xml",
        "normal_seed46.rou.xml",
        "peak_seed46.rou.xml",
    ]:
        fixed = run("fixed", route_name)
        rule = run("longest_queue", route_name)
        agent = average_stopped(model, route_name)
        print(f"{route_name:24s} {fixed:5.2f}  {rule:13.2f}  {agent:5.2f}")
