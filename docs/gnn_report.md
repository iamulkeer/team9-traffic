# Part 4: Graph neural networks for road congestion

**Status:** METR-LA, PEMS-BAY and Baku-Sim complete (both models trained, evaluated with the shared `eval`,
exported). Tables: `outputs/gnn/<dataset>/results_table.md` and `congestion_table.md`.

## 1. Goal

Predict traffic speed on every monitored road segment for the next 15, 30, 45 and 60 minutes, turn it into the
probability that each road becomes congested, and list the roads most at risk. Graph neural networks fit this
problem because congestion travels along the road network: a jam on one segment raises the risk on its
upstream neighbours minutes later.

## 2. Data and graph

- **METR-LA**: 207 loop detectors on Los Angeles freeways, speed every 5 minutes, March–June 2012 (34,272 time steps).
  8.1% of readings are missing (recorded as 0).
- **PEMS-BAY**: 325 sensors in the San Francisco Bay Area, 5-minute speed, January–June 2017 (52,128 time
  steps, 0.03% missing). Road graph with 2,369 links. Built with the team ETL; its distance file has no header
  row, so we added one to a local copy of the input file (the ETL code is unchanged).
- **Baku-Sim** (Part 1, simulated with SUMO on the Part 5 Baku network): 20 detectors at signalised junctions,
  5-minute speed / flow / occupancy, 60 days (2 March – 30 April 2026, 17,280 steps), speed in km/h, no missing
  values. Congestion also needs occupancy ≥ 5% (`congestion.json`). Same split rule; the test set is only 12 days.
- **Road graph**: weighted adjacency from road-network distance between sensors,
  `A_ij = exp(-(d_ij / σ)^2)`, set to 0 below 0.1 (the standard DCRNN construction). We rebuilt it from the
  raw distances and it matches the published matrix exactly. The graph is directed (traffic flows one way),
  with 1,722 non-zero links among 207 sensors.
- **Setup** (team contract v1, shared with every forecasting model): data, chronological 70/10/20 split
  by time, windows and congestion labels from `data_etl`; input = last 12 readings (1 h) of speed + time of
  day; output = next 12 readings; missing values excluded from the training loss and from the metrics. All
  numbers below come from the shared `eval` module on the shared test split (6,843 windows × 207 sensors).

## 3. Models

**STGCN** (Yu et al., 2018). Two "sandwich" blocks of gated temporal convolution → spectral graph convolution
(Chebyshev polynomials of the graph Laplacian, order 3) → gated temporal convolution. Uses an undirected
version of the graph. We changed the output layer to predict all 12 future steps at once instead of training
one model per horizon, so both models are trained and evaluated identically. ~247k parameters.

**Graph WaveNet** (Wu et al., 2019). Stacked dilated causal convolutions (receptive field 13 steps) with gating,
and after each one a diffusion graph convolution over three graphs: forward and backward road transitions, plus
an **adaptive adjacency matrix learned from data** (`softmax(ReLU(E1·E2))`, node embeddings of size 10).
The learned matrix lets the model discover relationships that road distance misses. ~301k parameters.

**Training**: Adam (lr 0.001, weight decay 0.0001), masked MAE loss, batch 64, gradient clipping 5,
up to 100 epochs, early stopping on validation MAE (patience 15). STGCN additionally halves the learning
rate every 10 epochs. Paper default hyperparameters, no tuning; the same settings on both datasets.
Trained on a laptop RTX 4050 GPU, no server GPU time used. METR-LA: STGCN ≈ 25 min, Graph WaveNet ≈ 1 h.
PEMS-BAY: STGCN ≈ 55 min (59 epochs, best 43), Graph WaveNet ≈ 3.5 h (74 epochs, best 58).

## 4. From speed forecast to congestion risk

- **Congestion** = speed below 60% of the road's free-flow speed (85th percentile of its training speeds).
  About 11% of test readings are congested. Same rule and thresholds as the team's `labels.npy`.
- **Probability**: the forecast is converted into a score `(threshold − predicted speed) / typical error`, where
  the typical error is the model's validation error for that road and horizon. An isotonic regression fitted on
  the validation period maps the score to a calibrated probability. No retraining is needed if the
  definition changes.
- **Calendar-prior variant**: logistic regression on the score plus how often the road was congested at the
  same time of week during training, plus whether it is congested now. Fitted on validation only.
- **Stacked variant** (`gnn.stack`, §5.5): a LightGBM classifier whose inputs are the GNN forecast for the
  next hour plus the last hour of measured speeds, the neighbours' current speed and the calendar frequency.
  One model for all 12 horizons, fitted on the validation split only. Every input comes from the 12-step
  input window, so the live `gnn.predict` and the exported files use exactly the same features.
- **Exported (since Dec 18)**: the stacked probability. It is `p_congested` in `forecast.parquet`, the top-k
  list, the risk maps and the live `gnn.predict`. The forecast-only probability stays available
  (`GNN_PROBA=calibrated`) and is reported below for comparison, as is the prior variant.
- **Top-k risk**: at each forecast time, the 10 roads with the highest probability.
- **Evaluation**: PR-AUC (congestion is rare, so ROC-AUC alone flatters every model), F1, Brier score and
  precision@10. All are reported on all roads and on **onset** cases (roads free-flowing at forecast time), and
  compared with persistence ("congested now → congested later") and historical frequency.

## 5. Results

### 5.1 Forecast accuracy (shared `eval`)

**METR-LA test.** MAE / RMSE (mph) / MAPE.

| Model | 15 min | 30 min | 45 min | 60 min |
| --- | --- | --- | --- | --- |
| **Graph WaveNet (ours)** | **2.69 / 5.16 / 7.02%** | **3.07 / 6.17 / 8.45%** | **3.31 / 6.78 / 9.36%** | **3.49 / 7.21 / 10.01%** |
| STGCN (ours) | 2.73 / 5.28 / 7.08% | 3.10 / 6.32 / 8.54% | 3.33 / 6.93 / 9.46% | 3.51 / 7.35 / 10.12% |
| LightGBM (team baseline) | 3.05 / 5.54 / 8.24% | 3.48 / 6.47 / 9.85% | 3.70 / 6.93 / 10.78% | 3.85 / 7.22 / 11.42% |
| Persistence (team baseline) | 3.49 / 6.41 / 8.61% | 4.19 / 8.04 / 10.86% | 4.80 / 9.28 / 12.79% | 5.35 / 10.32 / 14.53% |
| Historical average (team baseline) | 4.19 / 7.86 / 13.04% | same | same | same |
| *Graph WaveNet, published* | *2.69 / 5.15 / 6.90%* | *3.07 / 6.22 / 8.37%* | — | *3.53 / 7.37 / 10.01%* |
| *DCRNN, published* | *2.77 / 5.38 / 7.30%* | *3.15 / 6.45 / 8.80%* | — | *3.60 / 7.60 / 10.50%* |
| *STGCN, as reported in the Graph WaveNet paper* | *2.88 / 5.74 / 7.62%* | *3.47 / 7.24 / 9.57%* | — | *4.59 / 9.40 / 12.70%* |

Published rows (italic) come from the papers, which use a slightly different split (DCRNN, by sample); they are
there for orientation.

- **Graph WaveNet reproduces the published result.** It is the same at 15 and 30 min and slightly better at
  60 min. Its 60-min error is 9% below LightGBM's and 35% below persistence.
- **Our STGCN is much stronger than the published STGCN** (60-min MAE 3.51 vs 4.59) and nearly matches Graph
  WaveNet. The differences from the original setup: one model predicts all 12 steps at once, it is trained with
  MAE loss instead of MSE, it receives time of day as an input, and the learning rate halves every 10 epochs.
- The two GNNs differ by only 0.01–0.04 mph MAE. On this dataset the training recipe matters more than the
  architecture.
- The models were trained before the team split existed, on the DCRNN split by sample. Their training and
  validation targets end before the contract test period starts (step 27,410 vs 27,418), so the test set was
  never seen. They were re-scored on the contract split without retraining.

**PEMS-BAY test, shared `eval`** (10,415 windows × 325 sensors; trained directly on the contract split).
MAE / RMSE (mph) / MAPE.

| Model | 15 min | 30 min | 45 min | 60 min |
| --- | --- | --- | --- | --- |
| **Graph WaveNet (ours)** | **1.30 / 2.73 / 2.71%** | **1.63 / 3.68 / 3.64%** | **1.81 / 4.15 / 4.20%** | **1.94** / 4.47 / **4.59%** |
| STGCN (ours) | 1.35 / 2.83 / 2.88% | 1.67 / 3.78 / 3.80% | 1.84 / 4.22 / 4.30% | 1.95 / 4.51 / 4.63% |
| LightGBM (team baseline) | 1.41 / 2.85 / 3.04% | 1.77 / 3.75 / 4.02% | 1.95 / 4.15 / 4.53% | 2.06 / **4.36** / 4.82% |
| Persistence (team baseline) | 1.59 / 3.39 / 3.23% | 2.17 / 4.95 / 4.64% | 2.63 / 6.07 / 5.80% | 3.04 / 6.99 / 6.82% |
| Historical average (team baseline) | 2.63 / 5.23 / 6.18% | same | same | same |
| *Graph WaveNet, published* | *1.30 / 2.74 / 2.73%* | *1.63 / 3.70 / 3.67%* | — | *1.95 / 4.52 / 4.63%* |
| *DCRNN, published* | *1.38 / 2.95 / 2.90%* | *1.74 / 3.97 / 3.90%* | — | *2.07 / 4.74 / 4.90%* |

- **Graph WaveNet again reproduces the published result** (equal at 15 / 30 min, slightly better at 60 min).
- **The margin over LightGBM is smaller than on METR-LA**: 6–8% lower MAE (vs 9–12%), and at 60 min LightGBM
  has the lower RMSE (4.36 vs 4.47), i.e. fewer large errors. PEMS-BAY traffic is smoother and more regular, so
  a strong tabular model gets closer.
- STGCN is again within 0.01–0.05 mph MAE of Graph WaveNet.

### 5.2 Congestion prediction

**METR-LA, shared `eval`**: F1 at p ≥ 0.5; precision@10 averaged over all issue times, nights included.

| Model | 15 min PR-AUC / AUROC / F1 / P@10 | 60 min PR-AUC / AUROC / F1 / P@10 |
| --- | --- | --- |
| **Graph WaveNet + stack (exported)** | **0.923 / 0.986 / 0.847 / 0.573** | **0.848 / 0.971 / 0.763 / 0.534** |
| STGCN + stack (exported) | 0.918 / 0.985 / 0.841 / 0.571 | 0.838 / 0.969 / 0.752 / 0.531 |
| Graph WaveNet, forecast only | 0.899 / 0.977 / 0.853 / 0.557 | 0.786 / 0.949 / 0.764 / 0.500 |
| STGCN, forecast only | 0.893 / 0.976 / 0.851 / 0.556 | 0.778 / 0.947 / 0.760 / 0.499 |
| LightGBM (team baseline) | 0.907 / 0.982 / 0.831 / 0.561 | 0.831 / 0.962 / 0.745 / 0.521 |
| Persistence (team baseline) | 0.853 / 0.965 / 0.818 / 0.538 | 0.590 / 0.876 / 0.640 / 0.424 |
| Historical average (team baseline) | 0.765 / 0.940 / 0.667 / 0.496 | 0.765 / 0.940 / 0.667 / 0.496 |

**Part 4 analysis**: PR-AUC on all roads and on **onset** cases (road free-flowing at issue time, the hard
case). Persistence here is binary ("congested now"); historical frequency is the share of training weeks in
which the road was congested at that time of week.

| Method | all 15 | all 30 | all 45 | all 60 | onset 15 | onset 30 | onset 45 | onset 60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Graph WaveNet | 0.899 | 0.849 | 0.814 | 0.786 | 0.472 | 0.490 | 0.524 | 0.553 |
| Graph WaveNet + calendar prior | **0.915** | **0.879** | **0.854** | **0.836** | **0.504** | **0.536** | **0.580** | **0.624** |
| STGCN | 0.893 | 0.840 | 0.804 | 0.778 | 0.445 | 0.464 | 0.497 | 0.527 |
| STGCN + calendar prior | 0.912 | 0.876 | 0.852 | 0.834 | 0.484 | 0.522 | 0.570 | 0.614 |
| Persistence (binary) | 0.688 | 0.592 | 0.514 | 0.449 | 0.023 | 0.031 | 0.039 | 0.045 |
| Historical frequency | 0.774 | 0.774 | 0.774 | 0.774 | 0.291 | 0.407 | 0.495 | 0.561 |
| Base rate | 0.112 | 0.112 | 0.112 | 0.112 | 0.023 | 0.031 | 0.039 | 0.045 |

Full tables with F1, Brier and precision@10 are in `outputs/gnn/metr-la/congestion_table.md`.

- **Both GNNs beat persistence and the calendar at every horizon.**
- **The exported (stacked) GNN probability beats LightGBM at every horizon** (§5.5).
- **LightGBM is slightly better than the forecast-only GNN probability** (PR-AUC 0.907 vs 0.899 at 15 min,
  0.831 vs 0.786 at 60 min), even though its speed forecast is clearly worse. It has a classifier trained
  directly on the congestion label, with calendar features. Our probability only thresholds the speed forecast.
- **Adding the calendar prior to the GNN closes that gap and beats LightGBM** at every horizon
  (0.915 / 0.836 at 15 / 60 min).
- **Onset is where the GNN adds the most.** Persistence cannot predict a new jam at all. At 15–30 min the GNN
  roughly doubles the historical-frequency PR-AUC. At 60 min the forecast alone is on par with the calendar
  (0.553 vs 0.561); with the prior it reaches 0.624.
- **Calibration**: the reliability plots (`reliability_test.png` in each run folder) lie close to the diagonal,
  so a probability of 0.7 means roughly a 70% chance of congestion.

**PEMS-BAY.** Congestion is rarer (5.2% of test readings).

| Model (shared `eval`) | 15 min PR-AUC / AUROC / F1 / P@10 | 60 min PR-AUC / AUROC / F1 / P@10 |
| --- | --- | --- |
| **Graph WaveNet + stack (exported)** | **0.943 / 0.995 / 0.876 / 0.370** | **0.854 / 0.984 / 0.783 / 0.334** |
| STGCN + stack (exported) | 0.941 / 0.995 / 0.871 / 0.369 | 0.852 / 0.984 / 0.781 / 0.333 |
| Graph WaveNet, forecast only | 0.920 / 0.990 / 0.875 / 0.361 | 0.789 / 0.965 / 0.768 / 0.310 |
| STGCN, forecast only | 0.917 / 0.990 / 0.870 / 0.357 | 0.787 / 0.963 / 0.764 / 0.305 |
| LightGBM (team baseline) | 0.938 / 0.994 / 0.864 / 0.366 | 0.844 / 0.982 / 0.768 / 0.325 |
| Persistence (team baseline) | 0.882 / 0.990 / 0.842 / 0.353 | 0.529 / 0.932 / 0.595 / 0.257 |
| Historical average (team baseline) | 0.770 / 0.968 / 0.706 / 0.295 | 0.770 / 0.968 / 0.706 / 0.294 |

| Method | all 15 | all 30 | all 45 | all 60 | onset 15 | onset 30 | onset 45 | onset 60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Graph WaveNet | 0.920 | 0.853 | 0.816 | 0.789 | 0.468 | 0.500 | 0.548 | 0.582 |
| Graph WaveNet + calendar prior | 0.933 | 0.883 | 0.857 | 0.840 | **0.494** | **0.549** | **0.614** | **0.661** |
| STGCN | 0.917 | 0.848 | 0.814 | 0.787 | 0.448 | 0.489 | 0.549 | 0.580 |
| STGCN + calendar prior | 0.929 | 0.880 | 0.855 | 0.837 | 0.476 | 0.540 | 0.609 | 0.654 |
| LightGBM (team baseline) | **0.938** | **0.886** | **0.861** | **0.844** | — | — | — | — |
| Persistence (binary) | 0.718 | 0.567 | 0.460 | 0.375 | 0.009 | 0.014 | 0.018 | 0.022 |
| Historical frequency | 0.763 | 0.763 | 0.763 | 0.763 | 0.230 | 0.398 | 0.508 | 0.579 |
| Base rate | 0.052 | 0.052 | 0.052 | 0.052 | 0.009 | 0.014 | 0.018 | 0.022 |

- The METR-LA pattern holds: the GNNs beat persistence and the calendar everywhere, onset is where they add
  most (2× the calendar at 15 min), and the calibration is close to perfect.
- **Here LightGBM stays ahead on PR-AUC even against the GNN + calendar prior**, by 0.003–0.005 (within noise
  of one run, but consistently). The GNN has the higher F1 at p ≥ 0.5 up to 45 min and ties at 60 min.
  The stacked variant (exported) beats LightGBM at every horizon here too (§5.5), including on onset.

### 5.3 What Graph WaveNet learned about the road network

Graph WaveNet learns an extra adjacency matrix with no access to the road map. We compared it with the road
graph (`outputs/gnn/metr-la/figures/gwnet/`: `adj_heatmap.png`, `learned_vs_distance.png`,
`learned_links_map.html`, `learned_graph_stats.json`):

- The learned matrix is **dense and nearly uniform** (weights 0.002–0.02 against a uniform 1/207 ≈ 0.005). It
  is not a sparse copy of the road graph.
- Its structure consists of **columns, not blocks**: a small set of "hub" sensors receives high weight from many
  sensors across the network. These sensors act as network-wide traffic indicators.
- Only **7% of the 300 strongest learned links are road-graph neighbours** (twice the 3.5% expected by chance).
  Their median straight-line length is 10.4 km, the same as random sensor pairs (10.3 km); 76% are longer than 5 km.
- **Interpretation**: local spread is already handled by the two road-distance graphs. The adaptive matrix adds
  **long-range, network-wide correlation**: freeways that slow down at the same time of day for the same reasons
  without being physically connected. It should not be read as "hidden roads"; these are correlations, not
  causal paths.
- **PEMS-BAY shows the same picture** (`outputs/gnn/pems-bay/figures/gwnet/`): 6% of the top-300 learned links
  are road-graph neighbours (2.2% expected by chance), median length 9.9 km vs 10.4 km for random pairs, 83%
  longer than 5 km.

### 5.4 Risk map examples

`risk_map.html` colours each sensor by its (exported, stacked) congestion probability 30 minutes ahead and rings
the 10 highest-risk roads in black. The map shows the busiest weekday 17:00 of the test period:

- METR-LA, issued 2012-06-21 17:00: **10 of the top 10** became congested, for both models (9 of 10 with the
  forecast-only probability).
- PEMS-BAY, issued 2017-06-07 17:00: **10 of the top 10** for both models.

A single map is an illustration. The precision@10 values in §5.2 are the evidence.

### 5.5 Robustness checks and a stronger congestion probability

All numbers in this section are on the test split. Intervals are 95% **day-block bootstrap** intervals
(1,000 draws; whole test days are resampled, so the strong correlation within a day is kept). They cover the
uncertainty from the test data, not from training randomness (one training run per model). Files:
`outputs/gnn/<dataset>/analysis/` (`python -m gnn.analysis`, `python -m gnn.stack`).

**Is the speed-forecast gain over LightGBM real?** Yes, on both datasets and at every horizon. MAE gap,
Graph WaveNet minus LightGBM (mph, negative = GNN better):

| Dataset | 15 min | 30 min | 45 min | 60 min |
| --- | --- | --- | --- | --- |
| METR-LA | −0.35 [−0.38, −0.32] | −0.41 [−0.45, −0.37] | −0.39 [−0.43, −0.35] | −0.36 [−0.40, −0.31] |
| PEMS-BAY | −0.11 [−0.13, −0.10] | −0.14 [−0.18, −0.12] | −0.14 [−0.20, −0.10] | −0.12 [−0.19, −0.07] |

Averaging the two GNNs' forecasts lowers the error a little further (60-min gap −0.41 on METR-LA, −0.17 on
PEMS-BAY), so the models make partly different mistakes.

**Where does the error come from?** MAE split by the traffic state at the target time (60 min, Graph
WaveNet vs LightGBM):

| Dataset | free-flowing | congested | jam starts (onset) | jam clears (recovery) |
| --- | --- | --- | --- | --- |
| METR-LA | **2.62** vs 2.86 | **10.44** vs 11.77 | **16.77** vs 17.06 | 10.15 vs 10.15 |
| PEMS-BAY | **1.56** vs 1.67 | **8.94** vs 9.11 | 12.96 vs **12.37** | **7.77** vs 8.46 |

The GNN is better in steady traffic and inside jams. **A jam that has not started yet is hard for every
model** (errors of 12–17 mph, five to ten times the free-flow error): the forecasts react late and too
smoothly. On PEMS-BAY LightGBM is slightly better there at 30–60 min.

**A stronger congestion probability.** The forecast-only probability loses to LightGBM's classifier on
PR-AUC (§5.2), and the intervals confirm the gap is real (e.g. −0.045 [−0.052, −0.039] at 60 min on
METR-LA). The stacked variant combines the GNN forecast with the inputs LightGBM uses, and wins clearly
(shared `eval`, PR-AUC; gap to LightGBM with interval):

| Dataset, model | 15 min | 30 min | 45 min | 60 min |
| --- | --- | --- | --- | --- |
| METR-LA, Graph WaveNet + stack | **0.923** (+0.015 [0.013, 0.018]) | **0.888** (+0.019 [0.015, 0.023]) | **0.866** (+0.019 [0.014, 0.024]) | **0.848** (+0.017 [0.012, 0.023]) |
| METR-LA, STGCN + stack | 0.918 (+0.010) | 0.880 (+0.010) | 0.855 (+0.008) | 0.838 (+0.007, interval includes 0) |
| METR-LA, LightGBM | 0.907 | 0.870 | 0.847 | 0.831 |
| PEMS-BAY, Graph WaveNet + stack | **0.943** (+0.006 [0.005, 0.007]) | **0.896** (+0.011 [0.008, 0.014]) | **0.871** (+0.010 [0.006, 0.015]) | **0.854** (+0.010 [0.005, 0.017]) |
| PEMS-BAY, STGCN + stack | 0.941 (+0.003) | 0.894 (+0.008) | 0.869 (+0.008) | 0.852 (+0.008) |
| PEMS-BAY, LightGBM | 0.938 | 0.886 | 0.861 | 0.844 |

- With the stack, both GNNs beat every baseline on **every** congestion metric of the shared evaluation (PR-AUC,
  AUROC, F1, precision@10) at every horizon on both datasets, and the Brier score is lower too (better
  calibrated).
- It also helps most where it matters: onset PR-AUC (jam not yet started) at 60 min rises from 0.55 to **0.64**
  on METR-LA (LightGBM 0.61) and from 0.58 to **0.68** on PEMS-BAY (LightGBM 0.67).
- The most important inputs are the GNN forecast itself (the threshold distance `z` and the lowest forecast
  speed up to that horizon), then the calendar frequency. The GNN forecast carries information that recent
  speeds and the calendar alone do not.
- Status: **exported since Dec 18** (`forecast.parquet`, top-k, risk maps and the live `gnn.predict` give the
  same probabilities). `GNN_PROBA=calibrated` switches back to the forecast-only probability.

### 5.6 Baku-Sim (simulated Baku network)

Same settings as METR-LA (speed + time of day as inputs; flow and occupancy are not used), trained on the laptop
(about 10 s per epoch). Speed in km/h. `outputs/gnn/baku-sim/` and `outputs/gnn_stgcn/baku-sim/`.

| Model | MAE 15 / 30 / 45 / 60 min | PR-AUC 15 / 60 min | F1 15 / 60 min | P@10 15 / 60 min |
| --- | --- | --- | --- | --- |
| **Graph WaveNet + stack (exported)** | 9.75 / 9.81 / 9.83 / 9.92 | **0.711 / 0.692** | **0.578 / 0.559** | **0.214 / 0.212** |
| **STGCN + stack (exported)** | **9.64 / 9.73 / 9.82 / 9.92** | 0.709 / 0.691 | 0.574 / 0.556 | 0.213 / 0.212 |
| LightGBM (team baseline) | 11.13 / 11.17 / 11.08 / 11.22 | 0.692 / 0.677 | 0.558 / 0.541 | 0.206 / 0.206 |
| SARIMA (team baseline) | 11.65 / 11.70 / 11.72 / 11.75 | 0.368 / 0.337 | 0.405 / 0.393 | 0.166 / 0.166 |
| Historical average (team baseline) | 11.97 / 11.97 / 11.97 / 11.96 | 0.283 / 0.283 | 0.359 / 0.359 | 0.165 / 0.165 |
| Persistence (team baseline) | 13.19 / 13.45 / 13.55 / 13.72 | 0.528 / 0.476 | 0.402 / 0.382 | 0.166 / 0.163 |

- **The data are much noisier than the real freeways.** The 5-minute speed of a junction approach depends on
  the signal phase and on the few cars that happen to pass: the correlation of speed with the value 5 minutes
  earlier is about 0.55 (METR-LA: above 0.9). Errors are therefore high for every model and almost flat across
  horizons; persistence is the worst model even at 15 minutes.
- **Both GNNs have the lowest error at every horizon**, about 1.3–1.5 km/h (12%) below LightGBM. The day-block
  bootstrap interval excludes 0 at every horizon for both models (`outputs/gnn/baku-sim/analysis/`).
- **Congestion: the stack is essential here.** The forecast-only probability is far below LightGBM (PR-AUC 0.53
  vs 0.68 at 60 min) because a smoothed speed forecast cannot see the occupancy part of the label. With the
  stack both GNNs beat every baseline on PR-AUC, AUROC, F1, P@10 and Brier at every horizon. The PR-AUC gain over
  LightGBM is +0.015 to +0.019; its interval excludes 0 at 15–45 min, not at 60 min (only 12 test days).
- Risk map (`figures/gwnet/risk_map.html`, busiest weekday 17:00 of the test period, 2026-04-29, 30 min ahead):
  10 of the top 10 roads became congested, for both models. A single example, not evidence.
- The learned adjacency says little here: all 20 detectors lie within 0.7 km of each other and the road graph already
  links a third of all pairs.

## 6. Limitations

- One training run per model (single seed). The bootstrap intervals (§5.5) cover the test-data uncertainty,
  not the variation between training runs.
- Predicting the start of a jam remains weak for every model (§5.5). The forecasts react late and too smoothly.
- Graph WaveNet / STGCN use paper defaults; no hyperparameter search.
- METR-LA and PEMS-BAY are US freeways (2012, 2017); the models do not transfer to Baku without data from there.
- The congestion threshold is a modelling choice, not an official definition.
- Missing data is only masked, not imputed; on METR-LA about 6% of time steps have all sensors missing.
- Baku-Sim is simulated, small (20 sensors, 12 test days) and noisy (§5.6): its numbers show the pipeline works on
  the Baku network, not how well the models would do on real Baku traffic.
