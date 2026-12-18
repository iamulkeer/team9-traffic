r"""Remove the roads where cars would get trapped or isolated, and keep only roads for cars.

    python simulation\clean_map.py  path\to\osm.net.xml.gz  path\to\baku.net.xml

Keeps: the largest part of the network where cars can drive between any two roads,
plus the roads at the border where cars enter or leave that part.
"""

import os
import subprocess
import sys

import sumolib

src, dst = sys.argv[1], sys.argv[2]


def drives(e, o):
    """True if a passenger car can really turn from road e into road o (some lane connection allows it)."""
    return any(
        c.getFromLane().allows("passenger") and c.getToLane().allows("passenger")
        for c in e.getConnections(o)
    )


net = sumolib.net.readNet(src, withPrograms=True)
edges = {e.getID(): e for e in net.getEdges() if e.allows("passenger")}
succ = {
    i: [o.getID() for o in e.getOutgoing() if o.getID() in edges and drives(e, o)]
    for i, e in edges.items()
}
pred = {i: [] for i in edges}
for a, targets in succ.items():
    for b in targets:
        pred[b].append(a)

# largest strongly connected part (Kosaraju)
order, seen = [], set()
for s in edges:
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
seen, comps = set(), []
for s in reversed(order):
    if s in seen:
        continue
    seen.add(s)
    stack, comp = [s], []
    while stack:
        n = stack.pop()
        comp.append(n)
        for p in pred[n]:
            if p not in seen:
                seen.add(p)
                stack.append(p)
    comps.append(comp)
main = set(max(comps, key=len))

keep = set(main)
for i in edges:
    if i in main:
        continue
    if not pred[i] and any(t in main for t in succ[i]):  # a road where cars ENTER the area
        keep.add(i)
    if not succ[i] and any(p in main for p in pred[i]):  # a road where cars LEAVE the area
        keep.add(i)

keep_file = os.path.splitext(dst)[0] + "_keep_edges.txt"
open(keep_file, "w").write("\n".join(sorted(keep)) + "\n")
print(
    f"roads for cars: {len(edges)}  ->  keeping {len(keep)} ({len(main)} in the main part + {len(keep) - len(main)} entry/exit roads)"
)

subprocess.run(
    [
        sumolib.checkBinary("netconvert"),
        "-s",
        src,
        "--keep-edges.input-file",
        keep_file,
        "--output.street-names",
        "true",
        "-o",
        dst,
    ],
    check=True,
)
print("written:", dst)
