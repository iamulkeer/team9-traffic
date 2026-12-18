r"""Build a Webster fixed-time program for every traffic light of the grid.

    python simulation\make_webster.py

Webster's method: from the average traffic flow on each approach it computes the best cycle length
and splits the green time between the phases in proportion to the critical flows.
The flows are measured from the TRAINING traffic files (normal + peak, seeds 42-44).
"""

import glob
import os
import re
from collections import Counter

import sumolib

HERE = os.path.dirname(os.path.abspath(__file__))  # the simulation folder
NET = os.path.join(HERE, "network", "grid_4x4_fixed.net.xml")
OUT = os.path.join(HERE, "config", "tls_webster.add.xml")
SATURATION = 1800.0  # cars per hour that one lane can discharge during green
YELLOW, LOST_PER_PHASE, MIN_GREEN, MAX_CYCLE, MIN_CYCLE = 3, 5, 7, 90, 24

# 1. average flow (cars per hour) on every road, from the training route files
files = [
    f
    for s in ("normal", "peak")
    for e in (42, 43, 44)
    for f in glob.glob(os.path.join(HERE, "routes", f"{s}_seed{e}.rou.xml"))
]
count = Counter()
for f in files:
    for edges in re.findall(r'edges="([^"]+)"', open(f).read()):
        count.update(edges.split())
flow = {e: n / len(files) for e, n in count.items()}  # every file is one hour

net = sumolib.net.readNet(NET, withPrograms=True)
rows = ["<additional>"]
for tls in net.getTrafficLights():
    conns = tls.getConnections()
    program = tls.getPrograms()["0"]
    states = [p.state for p in program.getPhases()]
    greens = list(dict.fromkeys(s for s in states if "y" not in s and ("G" in s or "g" in s)))
    lanes = [{c[0].getID() for c in conns if g[c[2]] in "Gg"} for g in greens]
    # critical flow ratio of each phase = busiest lane that ONLY this phase serves
    y = []
    for i, ls in enumerate(lanes):
        own = ls - set().union(*[o for j, o in enumerate(lanes) if j != i])
        ratios = []
        for ln in own:
            edge = net.getLane(ln).getEdge()
            ratios.append(flow.get(edge.getID(), 0) / edge.getLaneNumber() / SATURATION)
        y.append(max(ratios) if ratios else 0.02)
    n, Y = len(greens), sum(y)
    lost = LOST_PER_PHASE * n
    cycle = MAX_CYCLE if Y >= 0.85 else min(MAX_CYCLE, max(MIN_CYCLE, (1.5 * lost + 5) / (1 - Y)))
    effective = cycle - lost
    share = [v / Y if Y > 0 else 1 / n for v in y]
    green_time = {g: max(MIN_GREEN, round(effective * share[i] + 2)) for i, g in enumerate(greens)}
    rows.append(f'    <tlLogic id="{tls.getID()}" type="static" programID="webster" offset="0">')
    for p in program.getPhases():
        d = YELLOW if "y" in p.state else green_time[p.state]
        rows.append(f'        <phase duration="{int(d)}" state="{p.state}"/>')
    rows.append("    </tlLogic>")
    print(
        f"{tls.getID():4s} flow ratios {[round(v, 2) for v in y]}  cycle {sum(green_time.values()) + YELLOW * n:3d} s  greens {list(green_time.values())}"
    )
rows.append("</additional>")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("\n".join(rows) + "\n")
print("written:", OUT)
