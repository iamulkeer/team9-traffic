r"""Judge a SUMO network before you hand it to the team.

python simulation\check_map.py path\to\baku.net.xml
"""

import sys
from collections import Counter

import sumolib

net = sumolib.net.readNet(sys.argv[1], withPrograms=True)


def drives(e, o):
    """True if a passenger car can really turn from road e into road o (some lane connection allows it)."""
    return any(
        c.getFromLane().allows("passenger") and c.getToLane().allows("passenger")
        for c in e.getConnections(o)
    )


edges = [e for e in net.getEdges() if e.allows("passenger")]
ids = [e.getID() for e in edges]

# ---- 1. can cars get from every road to every other road? (largest strongly connected part)
succ = {
    e.getID(): [o.getID() for o in e.getOutgoing() if o.allows("passenger") and drives(e, o)]
    for e in edges
}
pred = {i: [] for i in ids}
for a, targets in succ.items():
    for b in targets:
        pred[b].append(a)

order, seen = [], set()
for s in ids:
    if s in seen:
        continue
    seen.add(s)
    stack = [(s, iter(succ[s]))]
    while stack:
        node, it = stack[-1]
        for nxt in it:
            if nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, iter(succ[nxt])))
                break
        else:
            order.append(node)
            stack.pop()
seen, sizes = set(), []
for s in reversed(order):
    if s in seen:
        continue
    seen.add(s)
    stack, size = [s], 0
    while stack:
        n = stack.pop()
        size += 1
        for p in pred[n]:
            if p not in seen:
                seen.add(p)
                stack.append(p)
    sizes.append(size)
connected = max(sizes) / len(ids)

# roads outside the main part: border entries/exits are fine, isolated or trapped roads are not
main = None
seen2, comps = set(), []
for s in reversed(order):
    if s in seen2:
        continue
    seen2.add(s)
    stack, comp = [s], []
    while stack:
        n = stack.pop()
        comp.append(n)
        for p in pred[n]:
            if p not in seen2:
                seen2.add(p)
                stack.append(p)
    comps.append(comp)
main = set(max(comps, key=len))
entries_exits = [i for i in ids if i not in main and (not pred[i] or not succ[i])]
trapped = len(ids) - len(main) - len(entries_exits)

# ---- 2. traffic lights: how many, and how many green phases does each have?
greens_per_light = Counter()
for tls in net.getTrafficLights():
    programs = list(tls.getPrograms().values())
    if not programs:
        greens_per_light["unknown"] += 1
        continue
    states = {
        p.state
        for p in programs[0].getPhases()
        if "y" not in p.state and ("G" in p.state or "g" in p.state)
    }
    greens_per_light[len(states)] += 1
n_lights = len(net.getTrafficLights())

# ---- 3. how complicated are the signalised junctions? (roads entering each one)
legs = Counter(
    len({c[0].getEdge().getID() for c in tls.getConnections()}) for tls in net.getTrafficLights()
)

print(
    f"roads (passenger):          {len(ids)}   total length {sum(e.getLength() for e in edges) / 1000:.1f} km"
)
print(f"junctions:                  {len(net.getNodes())}")
print(f"traffic lights:             {n_lights}")
print(f"roads with 2+ lanes:        {sum(e.getLaneNumber() > 1 for e in edges)} of {len(ids)}")
print(f"roads in the main connected part: {len(main)} of {len(ids)}")
print(f"entry/exit roads at the border:    {len(entries_exits)}  (fine)")
print(f"isolated or trapped roads:         {trapped}  (want 0 to 3)")
print(
    "green phases per light:     "
    + ", ".join(f"{k} phases: {v} lights" for k, v in sorted(greens_per_light.items(), key=str))
)
print(
    "roads entering each light:  "
    + ", ".join(f"{k} roads: {v} lights" for k, v in sorted(legs.items()))
)
print()
print("hints:")
print(
    " - 8 to 30 traffic lights is a good size"
    + ("" if 8 <= n_lights <= 30 else "   <-- NOT in range")
)
print(
    " - trapped roads are where cars get stuck"
    + ("" if trapped <= 3 else "   <-- TOO MANY, run clean_map.py")
)
print(
    " - lights with 2 green phases fit our current agent; 3+ phases need the environment to be extended"
)
