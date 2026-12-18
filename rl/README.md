# Part 5 - SUMO + reinforcement learning (4x4 grid testbed)

One PPO or DQN policy, shared by all 12 traffic lights of a simulated 4x4 grid, decides every 5 s which road gets
green. It is compared with fixed-time (Webster), actuated and max-pressure control on traffic it never saw.

## Results (test seeds 45-49, never used for training)
Average waiting time per car in seconds (mean ± std over 5 seeds). "vs Webster" is the reduction against the fixed-time
baseline (positive = less waiting). dqn / ppo rows are the mean of 3 independently trained agents.

| scenario | controller | wait (s) | vs Webster |
|---|---|---|---|
| normal | fixed_webster | 13.0 ± 0.5 | +0.0% |
| normal | actuated | 11.7 ± 0.4 | +9.9% |
| normal | max_pressure | 15.8 ± 0.3 | -21.5% |
| normal | dqn | 11.4 ± 0.3 | +12.3% |
| normal | ppo | 10.9 ± 0.5 | +16.7% |
| peak | fixed_webster | 26.5 ± 1.2 | +0.0% |
| peak | actuated | 36.1 ± 4.9 | -36.2% |
| peak | max_pressure | 31.8 ± 3.1 | -20.1% |
| peak | dqn | 27.6 ± 3.1 | -4.3% |
| peak | ppo | 26.4 ± 1.5 | +0.5% |
| incident | fixed_webster | 14.4 ± 0.7 | +0.0% |
| incident | actuated | 12.6 ± 0.8 | +12.3% |
| incident | max_pressure | 25.2 ± 1.3 | -74.5% |
| incident | dqn | 12.8 ± 0.8 | +11.0% |
| incident | ppo | 12.2 ± 0.6 | +15.1% |

Reading: in normal traffic and in the incident scenario PPO cuts waiting by about 15-17% against a Webster-tuned
fixed-time plan. In peak traffic the learned controllers only tie with it (PPO +0.4%, DQN -4.3%).
SUMO's actuated lights and max-pressure are worse than Webster at peak on this grid.

## What is in the folders
| path | purpose |
|---|---|
| `simulation/network/grid_4x4_fixed.net.xml` | the map: 4x4 grid, 12 traffic lights (corner junctions have none) |
| `simulation/make_routes.py` | traffic files: `normal` and `peak` demand, one file per seed |
| `simulation/make_actuated.py`, `make_webster.py` | build the actuated and the Webster fixed-time programs |
| `environments/grid_env.py` | the environment (modes: rl, fixed, webster, actuated, longest_queue, max_pressure) |
| `environments/train_grid.py` | trains PPO / DQN with one shared policy (parameter sharing) |
| `environments/export_rl_eval.py` | writes `results/rl_eval.csv` in the team contract format |
| `simulation/check_map.py`, `clean_map.py` | check / clean an OSM-derived network (used for `sim/baku.net.xml`) |

## Reproduce
```
python simulation/make_routes.py --seeds 42 43 44 45 46 47 48 49
python simulation/make_webster.py
python environments/train_grid.py ppo --steps 300000 --seed 1      (repeat with seeds 2, 3; same for dqn)
python environments/export_rl_eval.py                              (about 10 minutes)
```

## Contract (contracts/CONTRACTS.md, section 6)
`results/rl_eval.csv` has the required columns: scenario, controller, seed, avg_wait_s, avg_queue_veh,
avg_travel_time_s, throughput_veh, episode_sim_s - 3 scenarios x 5 seeds per controller. `avg_queue_veh` is the average
number of stopped vehicles on the whole network; `throughput_veh` is the number of cars that finished their trip.
`incident` = normal traffic with road B1C1 slowed to 1 m/s from minute 20 to 35.

## Limits (please read)
- The agents were trained and tested on the 4x4 testbed with simulated traffic, not on the Baku map or real measurements.
  The Baku map (`sim/baku.net.xml`, Nasimi district, 8 lights) is delivered for Baku-Sim; the agent assumes two green
  phases per light, and 3 of the 8 Baku lights have three or four.
- `ppo_forecast` (agent with forecast input) and a pre-timed green wave are not implemented; the forecast file
  `pcong_for_rl.parquet` is indexed by Baku roads and cannot feed the 4x4 grid.
- Agents were trained on normal and peak traffic only. In peak traffic plus an incident the grid can jam for every
  controller (tested separately); a longest-queue rule coped best there.
- Webster plans use the average flow of the training traffic; all lights have offset 0 (no coordination).
