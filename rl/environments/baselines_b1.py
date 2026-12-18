import os
import random

import sumolib
import traci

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


def run(controller, route_name):
    """Run one hour and return the average number of stopped cars on B1's incoming roads."""
    route = os.path.join(ROOT, "simulation", "routes", route_name)
    cmd = [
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
    traci.start(cmd)
    links = traci.trafficlight.getControlledLinks(JUNCTION)
    in_lanes = sorted({lane[0][0] for lane in links if lane})
    group_lanes = [sorted({links[i][0][0] for i, c in enumerate(g) if c in "Gg"}) for g in GREENS]

    if controller != "fixed":  # fixed-time: we never touch the light
        traci.trafficlight.setRedYellowGreenState(JUNCTION, GREENS[0])
    current, green_time = 0, MIN_GREEN
    stopped = []

    while traci.simulation.getTime() < 3600:
        queues = [
            sum(traci.lane.getLastStepHaltingNumber(lane) for lane in lanes)
            for lanes in group_lanes
        ]
        steps = DELTA
        if controller != "fixed":
            if controller == "random":
                action = random.choice([0, 1])
            else:  # "longest_queue": green to the phase with more stopped cars
                action = 0 if queues[0] > queues[1] else 1 if queues[1] > queues[0] else current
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
        stopped.append(sum(traci.lane.getLastStepHaltingNumber(lane) for lane in in_lanes))
    traci.close()
    return sum(stopped) / len(stopped)


if __name__ == "__main__":
    for route_name in ["normal_seed42.rou.xml", "peak_seed42.rou.xml"]:
        print(route_name)
        for controller in ["fixed", "random", "longest_queue"]:
            print(
                f"   {controller:14s} average stopped cars at B1: {run(controller, route_name):.2f}"
            )
