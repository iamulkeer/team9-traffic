import os
import random
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import sumolib

try:
    import libsumo as traci  # optional: much faster than traci if it is installed
except ImportError:
    import traci

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the rl_4x4 folder
NET = os.path.join(ROOT, "simulation", "network", "grid_4x4_fixed.net.xml")
ACTUATED = os.path.join(ROOT, "simulation", "config", "tls_actuated.add.xml")
WEBSTER = os.path.join(ROOT, "simulation", "config", "tls_webster.add.xml")
DELTA, YELLOW, MIN_GREEN = (
    5,
    3,
    5,
)  # decide every 5 s; a switch costs 3 s of yellow; a green lasts at least 5 s
# roads where random incidents may happen during TRAINING (B1C1 is kept for the test, so the agent has never seen it)
TRAIN_INCIDENT_EDGES = ["B2C2", "C2B2", "B1B2", "C1C2"]


def yellow_between(current, nxt):
    """Lights that are green now and red in the next phase turn yellow first."""
    return "".join(
        "y" if (c in "Gg" and n == "r") else c for c, n in zip(current, nxt, strict=False)
    )


class GridEnv:
    """The whole 4x4 grid: 12 traffic lights, each one is an 'agent'.

    mode = "rl"            : the actions we give control the lights (used for training)
           "fixed"         : SUMO's own fixed-time cycle, we do not touch the lights
           "actuated"      : SUMO's own adaptive lights
           "longest_queue" : every light gives green to the side with more stopped cars
           "webster"       : fixed-time program tuned with Webster's method (simulation/make_webster.py)
           "max_pressure"  : every light gives green to the phase with the largest pressure
                             (cars waiting on the incoming lanes minus cars on the outgoing lanes)
    """

    def __init__(
        self,
        mode="rl",
        scenarios=("normal", "peak"),
        seeds=(42, 43, 44),
        queue_scale=20,
        incident_prob=0.0,
        switch_penalty=0.0,
    ):
        self.mode, self.scenarios, self.seeds = mode, scenarios, seeds
        self.queue_scale = queue_scale  # how many stopped cars count as "full" in the agent's view
        self.incident_prob = (
            incident_prob  # share of random hours that get an incident (used for training)
        )
        self.switch_penalty = switch_penalty  # reward lost every time a light switches (the 3 s of yellow are wasted time)
        net = sumolib.net.readNet(NET, withPrograms=True)
        self.edge_ids = [e.getID() for e in net.getEdges()]
        self.junctions = {}
        for tls in net.getTrafficLights():
            conns = tls.getConnections()  # (incoming lane, outgoing lane, signal index)
            states = [p.state for p in tls.getPrograms()["0"].getPhases()]
            # green phases = the phases without yellow in the fixed program
            greens = list(
                dict.fromkeys(s for s in states if "y" not in s and ("G" in s or "g" in s))
            )
            self.junctions[tls.getID()] = {
                "greens": greens,
                # for each green phase: the incoming lanes that have green in it
                "group_lanes": [
                    sorted({c[0].getID() for c in conns if g[c[2]] in "Gg"}) for g in greens
                ],
                "in_lanes": sorted({c[0].getID() for c in conns}),
                # for each green phase: the (incoming lane, outgoing lane) pairs that can move
                "links": [
                    sorted({(c[0].getID(), c[1].getID()) for c in conns if g[c[2]] in "Gg"})
                    for g in greens
                ],
            }
        self.ids = sorted(self.junctions)
        self.n_agents = len(self.ids)
        self.running = False
        self.incident, self.incident_on = None, False
        self.tripinfo = os.path.join(tempfile.gettempdir(), f"tripinfo_{os.getpid()}.xml")

    # ---------------------------------------------------------------- start a new hour
    def reset(self, options=None):
        if self.running:
            traci.close()
        if options and "route" in options:
            route_name = options["route"]
        else:
            route_name = f"{random.choice(self.scenarios)}_seed{random.choice(self.seeds)}.rou.xml"
        self.route_name = route_name
        self.incident = (options or {}).get(
            "incident"
        )  # e.g. {"edge": "B1C1", "start": 1200, "end": 2100, "speed": 1.0}
        if self.incident is None and random.random() < self.incident_prob:
            start = random.choice([600, 1200, 1800])
            self.incident = {
                "edge": random.choice(TRAIN_INCIDENT_EDGES),
                "start": start,
                "end": start + 900,
                "speed": 1.0,
            }
        self.incident_on = False
        cmd = [
            sumolib.checkBinary("sumo"),
            "-n",
            NET,
            "-r",
            os.path.join(ROOT, "simulation", "routes", route_name),
            "-e",
            "3600",
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
            "--duration-log.disable",
            "true",
            "--tripinfo-output",
            self.tripinfo,
        ]
        if self.mode == "actuated":
            cmd += ["-a", ACTUATED]
        elif self.mode == "webster":
            cmd += ["-a", WEBSTER]
        traci.start(cmd)
        self.running = True
        self.t, self.stopped_log = 0, []
        for j in self.ids:
            s = self.junctions[j]
            s["cur"], s["green_time"] = 0, MIN_GREEN
            if self.mode in ("rl", "longest_queue", "max_pressure"):
                traci.trafficlight.setRedYellowGreenState(j, s["greens"][0])
            elif self.mode == "actuated":
                traci.trafficlight.setProgram(j, "act")
            elif self.mode == "webster":
                traci.trafficlight.setProgram(j, "webster")
        return self._observe(), {}

    # ---------------------------------------------------------------- what the agents see
    def _queue(self, lanes):
        return sum(traci.lane.getLastStepHaltingNumber(lane) for lane in lanes)

    def _observe(self):
        """One row per light: [current phase, queue served by phase 0, queue served by phase 1]."""
        rows = []
        for j in self.ids:
            s = self.junctions[j]
            q = [self._queue(lanes) for lanes in s["group_lanes"]]
            rows.append(
                [s["cur"], min(q[0] / self.queue_scale, 1.0), min(q[1] / self.queue_scale, 1.0)]
            )
        return np.array(rows, dtype=np.float32)

    # ---------------------------------------------------------------- the rule-based controller
    def longest_queue_actions(self):
        acts = []
        for j in self.ids:
            s = self.junctions[j]
            q = [self._queue(lanes) for lanes in s["group_lanes"]]
            acts.append(0 if q[0] > q[1] else 1 if q[1] > q[0] else s["cur"])
        return acts

    def max_pressure_actions(self):
        """Max-pressure rule: green to the phase whose movements have the most cars waiting
        in front of them and the fewest cars on the road behind the junction."""
        acts = []
        for j in self.ids:
            s = self.junctions[j]
            pressure = [
                sum(
                    traci.lane.getLastStepVehicleNumber(a) - traci.lane.getLastStepVehicleNumber(b)
                    for a, b in links
                )
                for links in s["links"]
            ]
            best = max(pressure)
            acts.append(s["cur"] if pressure[s["cur"]] == best else pressure.index(best))
        return acts

    # ---------------------------------------------------------------- advance 5 seconds
    def _incident_tick(self):
        """A slow-down on one road: from 'start' to 'end' cars can only crawl on it."""
        inc = self.incident
        if not inc:
            return
        if not self.incident_on and inc["start"] <= self.t < inc["end"]:
            traci.edge.setMaxSpeed(inc["edge"], inc["speed"])
            self.incident_on = True
        elif self.incident_on and self.t >= inc["end"]:
            traci.edge.setMaxSpeed(inc["edge"], 13.89)  # back to the normal speed limit
            self.incident_on = False

    def _advance(self, seconds):
        for _ in range(seconds):
            self._incident_tick()
            traci.simulationStep()
            self.t += 1
            for j in self.ids:
                self.junctions[j]["green_time"] += 1

    def step(self, actions=None):
        if self.mode == "longest_queue":
            actions = self.longest_queue_actions()
        elif self.mode == "max_pressure":
            actions = self.max_pressure_actions()
        steps = DELTA
        switching = []
        if self.mode in ("rl", "longest_queue", "max_pressure") and actions is not None:
            for j, a in zip(self.ids, actions, strict=False):
                s, a = self.junctions[j], int(a)
                if a != s["cur"] and s["green_time"] >= MIN_GREEN:
                    traci.trafficlight.setRedYellowGreenState(
                        j, yellow_between(s["greens"][s["cur"]], s["greens"][a])
                    )
                    switching.append((j, a))
            if switching:
                self._advance(YELLOW)
                for j, a in switching:
                    s = self.junctions[j]
                    traci.trafficlight.setRedYellowGreenState(j, s["greens"][a])
                    s["cur"], s["green_time"] = a, 0
                steps = DELTA - YELLOW
        self._advance(steps)

        # reward of each light = minus the stopped cars on its own incoming lanes (scaled)
        rewards = np.array(
            [-self._queue(self.junctions[j]["in_lanes"]) / 10.0 for j in self.ids], dtype=np.float32
        )
        for j, _ in switching:  # a light that switched pays a small price
            rewards[self.ids.index(j)] -= self.switch_penalty
        self.stopped_log.append(sum(traci.edge.getLastStepHaltingNumber(e) for e in self.edge_ids))
        obs = self._observe()  # read before the hour ends, while SUMO is still open
        truncated = self.t >= 3600
        info = {"episode_metrics": self._finish()} if truncated else {}
        return obs, rewards, False, truncated, info

    # ---------------------------------------------------------------- results of the hour
    def _finish(self):
        unfinished = traci.simulation.getMinExpectedNumber()
        traci.close()  # closing makes SUMO write the trip file
        self.running = False
        waits, travels = [], []
        for _, el in ET.iterparse(self.tripinfo):
            if el.tag == "tripinfo":
                waits.append(float(el.get("waitingTime")))
                travels.append(float(el.get("duration")))
                el.clear()
        return {
            "route": self.route_name,
            "mean_waiting_time": float(np.mean(waits)),  # seconds a car spent stopped, on average
            "mean_travel_time": float(np.mean(travels)),  # seconds from start to finish, on average
            "mean_stopped": float(
                np.mean(self.stopped_log)
            ),  # cars stopped on the whole grid, average over the hour
            "finished": len(waits),  # cars that reached their destination
            "unfinished": int(unfinished),  # cars still on the road when the hour ended
        }

    def close(self):
        if self.running:
            traci.close()
            self.running = False
