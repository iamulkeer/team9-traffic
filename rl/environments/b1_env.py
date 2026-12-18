import os
import random

import gymnasium as gym
import numpy as np
import sumolib
import traci
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the rl_4x4 folder
NET = os.path.join(ROOT, "simulation", "network", "grid_4x4_fixed.net.xml")

JUNCTION = "B1"
GREENS = ["GGggrrrrGGggrrrr", "rrrrGGggrrrrGGgg"]  # the 2 green phases of B1
DELTA, YELLOW, MIN_GREEN = 5, 3, 5


def yellow_between(current, nxt):
    return "".join(
        "y" if (c in "Gg" and n == "r") else c for c, n in zip(current, nxt, strict=False)
    )


class B1Env(gym.Env):
    """One traffic light (B1). The agent picks which side gets green every 5 seconds."""

    def __init__(self, scenarios=("normal", "peak"), seeds=(42, 43, 44)):
        super().__init__()
        self.scenarios, self.seeds = scenarios, seeds
        # state: [current phase, queue served by phase 0, queue served by phase 1], all between 0 and 1
        self.observation_space = spaces.Box(0.0, 1.0, shape=(3,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)  # 0 = green for phase 0, 1 = green for phase 1
        self.running = False

    def _queues(self):
        return [
            sum(traci.lane.getLastStepHaltingNumber(lane) for lane in lanes)
            for lanes in self.group_lanes
        ]

    def _observe(self):
        q0, q1 = self._queues()
        return np.array([self.current, min(q0 / 20, 1.0), min(q1 / 20, 1.0)], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.running:
            traci.close()
        if options and "route" in options:
            route_name = options["route"]
        else:
            route_name = f"{random.choice(self.scenarios)}_seed{random.choice(self.seeds)}.rou.xml"
        route = os.path.join(ROOT, "simulation", "routes", route_name)
        traci.start(
            [
                sumolib.checkBinary("sumo"),
                "-n",
                NET,
                "-r",
                route,
                "-e",
                "3600",
                "--no-step-log",
                "true",
                "--no-warnings",
                "true",
            ]
        )
        self.running = True
        links = traci.trafficlight.getControlledLinks(JUNCTION)
        self.in_lanes = sorted({lane[0][0] for lane in links if lane})
        self.group_lanes = [
            sorted({links[i][0][0] for i, c in enumerate(g) if c in "Gg"}) for g in GREENS
        ]
        traci.trafficlight.setRedYellowGreenState(JUNCTION, GREENS[0])
        self.current, self.green_time = 0, MIN_GREEN
        return self._observe(), {}

    def step(self, action):
        action = int(action)
        steps = DELTA
        if action != self.current and self.green_time >= MIN_GREEN:
            traci.trafficlight.setRedYellowGreenState(
                JUNCTION, yellow_between(GREENS[self.current], GREENS[action])
            )
            for _ in range(YELLOW):
                traci.simulationStep()
            traci.trafficlight.setRedYellowGreenState(JUNCTION, GREENS[action])
            self.current, self.green_time, steps = action, 0, DELTA - YELLOW
        for _ in range(steps):
            traci.simulationStep()
            self.green_time += 1
        stopped = sum(traci.lane.getLastStepHaltingNumber(lane) for lane in self.in_lanes)
        reward = -stopped / 10.0  # scaled so the numbers are not too big for the network
        truncated = traci.simulation.getTime() >= 3600  # the hour is over
        return self._observe(), reward, False, truncated, {"stopped": stopped}

    def close(self):
        if self.running:
            traci.close()
            self.running = False
