import argparse
import math
import os
import random

import sumolib

HORIZON = 3600  # one simulated hour, in seconds


def rate_normal(t):
    # cars per hour at time t: about 1200 with a gentle wave
    return 1200 * (1 + 0.15 * math.sin(2 * math.pi * t / 1800))


def rate_peak(t):
    # 700 cars/h base plus a rush-hour bump that reaches 2800 at t=1800
    return 700 + 2100 * math.exp(-0.5 * ((t - 1800) / 700) ** 2)


PROFILES = {"normal": (rate_normal, 1400), "peak": (rate_peak, 2800)}  # (rate function, max rate)


def depart_times(rate, rate_max, rng):
    """Poisson process by thinning: draw candidate times at the max rate,
    keep each one with probability rate(t)/rate_max."""
    t, times = 0.0, []
    while True:
        t += rng.expovariate(rate_max / 3600.0)
        if t >= HORIZON:
            return times
        if rng.random() < rate(t) / rate_max:
            times.append(t)


ap = argparse.ArgumentParser()
ap.add_argument("--net", default="simulation/network/grid_4x4_fixed.net.xml")
ap.add_argument("--out", default="simulation/routes")
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
a = ap.parse_args()

net = sumolib.net.readNet(a.net)
edges = [e for e in net.getEdges() if e.allows("passenger")]
os.makedirs(a.out, exist_ok=True)

for name, (rate, rate_max) in PROFILES.items():
    for seed in a.seeds:
        rng = random.Random(seed)
        lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<routes>"]
        n = 0
        for t in depart_times(rate, rate_max, rng):
            while True:  # random origin and destination, at least 4 edges apart
                origin, dest = rng.sample(edges, 2)
                path, _ = net.getShortestPath(origin, dest)
                if path and len(path) >= 4:
                    break
            route = " ".join(e.getID() for e in path)
            lines.append(
                f'    <vehicle id="{n}" depart="{t:.2f}"><route edges="{route}"/></vehicle>'
            )
            n += 1
        lines.append("</routes>")
        open(f"{a.out}/{name}_seed{seed}.rou.xml", "w").write("\n".join(lines) + "\n")
        print(name, seed, n, "vehicles")
