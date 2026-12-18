import os
import random

import sumolib
import traci

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the rl_4x4 folder
NET = os.path.join(ROOT, "simulation", "network", "grid_4x4_fixed.net.xml")
ROUTE = os.path.join(ROOT, "simulation", "routes", "peak_seed42.rou.xml")

JUNCTION = "B1"
GREENS = [
    "GGggrrrrGGggrrrr",
    "rrrrGGggrrrrGGgg",
]  # the 2 green phases of B1 (copied from the network file)
DELTA = 5  # the agent decides every 5 seconds
YELLOW = 3  # a switch costs 3 seconds of yellow
MIN_GREEN = 5  # a green must last at least 5 seconds


def yellow_between(current, nxt):
    """Lights that are green now and red in the next phase turn yellow first."""
    return "".join(
        "y" if (c in "Gg" and n == "r") else c for c, n in zip(current, nxt, strict=False)
    )


cmd = [
    sumolib.checkBinary("sumo"),
    "-n",
    NET,
    "-r",
    ROUTE,
    "-e",
    "3600",
    "--no-step-log",
    "true",
    "--no-warnings",
    "true",
]
traci.start(cmd)

links = traci.trafficlight.getControlledLinks(
    JUNCTION
)  # for each signal letter: which lane it controls
in_lanes = sorted({lane[0][0] for lane in links if lane})
group_lanes = [sorted({links[i][0][0] for i, c in enumerate(g) if c in "Gg"}) for g in GREENS]
print("lanes served by phase 0:", group_lanes[0])
print("lanes served by phase 1:", group_lanes[1])

traci.trafficlight.setRedYellowGreenState(JUNCTION, GREENS[0])
current, green_time = 0, MIN_GREEN
rewards = []

while traci.simulation.getTime() < 3600:
    # 1. OBSERVE: current phase + number of halting cars served by each phase
    queues = [
        sum(traci.lane.getLastStepHaltingNumber(lane) for lane in lanes) for lanes in group_lanes
    ]
    state = [current] + queues

    # 2. ACT: a random choice for now (the RL agent will replace this line)
    action = random.choice([0, 1])
    steps = DELTA
    if action != current and green_time >= MIN_GREEN:
        traci.trafficlight.setRedYellowGreenState(
            JUNCTION, yellow_between(GREENS[current], GREENS[action])
        )
        for _ in range(YELLOW):
            traci.simulationStep()
        traci.trafficlight.setRedYellowGreenState(JUNCTION, GREENS[action])
        current, green_time, steps = action, 0, DELTA - YELLOW
    for _ in range(steps):
        traci.simulationStep()
        green_time += 1

    # 3. REWARD: minus the number of halting cars on all incoming lanes
    reward = -sum(traci.lane.getLastStepHaltingNumber(lane) for lane in in_lanes)
    rewards.append(reward)
    t = int(traci.simulation.getTime())
    if t % 300 == 0:
        print(f"t={t:4d} state={state} action={action} reward={reward}")

print("average reward per decision:", round(sum(rewards) / len(rewards), 2))
traci.close()
