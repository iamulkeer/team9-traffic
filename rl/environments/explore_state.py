import os

import sumolib
import traci

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the rl_4x4 folder
NET = os.path.join(ROOT, "simulation", "network", "grid_4x4_fixed.net.xml")
ROUTE = os.path.join(ROOT, "simulation", "routes", "peak_seed42.rou.xml")
JUNCTION = "B1"  # one of the 4 central junctions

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
traci.start(cmd)  # starts SUMO and connects to it

lanes = sorted(set(traci.trafficlight.getControlledLanes(JUNCTION)))
print("Incoming lanes of", JUNCTION, ":", lanes)
print("time | signal state | vehicles per lane | halting per lane")

while traci.simulation.getTime() < 3600:
    traci.simulationStep()  # advance the simulation by 1 second
    t = int(traci.simulation.getTime())
    if t % 300 == 0:  # print every 5 simulated minutes
        state = traci.trafficlight.getRedYellowGreenState(JUNCTION)
        vehicles = [traci.lane.getLastStepVehicleNumber(lane) for lane in lanes]
        halting = [traci.lane.getLastStepHaltingNumber(lane) for lane in lanes]
        print(f"{t:4d} | {state} | {vehicles} | {halting}")

traci.close()
