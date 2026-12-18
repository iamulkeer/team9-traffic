import os

import sumolib

HERE = os.path.dirname(os.path.abspath(__file__))  # the simulation folder
NET = os.path.join(HERE, "network", "grid_4x4_fixed.net.xml")
OUT = os.path.join(HERE, "config", "tls_actuated.add.xml")

net = sumolib.net.readNet(NET, withPrograms=True)  # withPrograms=True also reads the light programs
rows = ["<additional>"]
for tls in net.getTrafficLights():
    static = tls.getPrograms()["0"]  # the fixed-time program that is already in the network
    rows.append(f'    <tlLogic id="{tls.getID()}" type="actuated" programID="act" offset="0">')
    for phase in static.getPhases():
        if "y" in phase.state:  # yellow phase: keep as it is
            rows.append(f'        <phase duration="{int(phase.duration)}" state="{phase.state}"/>')
        else:  # green phase: it may last between 10 and 60 seconds depending on the traffic
            rows.append(
                f'        <phase duration="{int(phase.duration)}" minDur="10" maxDur="60" state="{phase.state}"/>'
            )
    rows.append("    </tlLogic>")
rows.append("</additional>")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("\n".join(rows) + "\n")
print("written:", OUT)
