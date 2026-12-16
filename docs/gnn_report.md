# Part 4: Graph neural networks for road congestion

**Status:** METR-LA complete (both models trained, evaluated with the shared `eval`, exported).
PEMS-BAY and Baku-Sim are not trained yet. Tables: `outputs/gnn/metr-la/results_table.md` and `congestion_table.md`.

## 1. Goal

Predict traffic speed on every monitored road segment for the next 15, 30, 45 and 60 minutes, turn it into the
probability that each road becomes congested, and list the roads most at risk. Graph neural networks fit this
problem because congestion travels along the road network: a jam on one segment raises the risk on its
upstream neighbours minutes later.

## 2. Data and graph

- **METR-LA**: 207 loop detectors on Los Angeles freeways, speed every 5 minutes, March–June 2012 (34,272 time steps).
  8.1% of readings are missing (recorded as 0).
- **PEMS-BAY** (if time allows): 325 sensors in the San Francisco Bay Area, January–June 2017.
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
rate every 10 epochs. Paper default hyperparameters, no tuning.
Trained on a laptop RTX 4050 GPU (STGCN ≈ 25 min, Graph WaveNet ≈ 1 h of GPU time at full speed).

## 4. From speed forecast to congestion risk

- **Congestion** = speed below 60% of the road's free-flow speed (85th percentile of its training speeds).
  About 11% of test readings are congested. Same rule and thresholds as the team's `labels.npy`.
- **Probability**: the forecast is converted into a score `(threshold − predicted speed) / typical error`, where
  the typical error is the model's validation error for that road and horizon. An isotonic regression fitted on
  the validation period maps the score to a calibrated probability. No retraining is needed if the
  definition changes.
- **Calendar-prior variant**: logistic regression on the score plus how often the road was congested at the
  same time of week during training, plus whether it is congested now. Fitted on validation only.
- **Exported**: the forecast-only probability (`p_congested` in `forecast.parquet`). The prior variant is
  reported below for comparison only.
- **Top-k risk**: at each forecast time, the 10 roads with the highest probability.
- **Evaluation**: PR-AUC (congestion is rare, so ROC-AUC alone flatters every model), F1, Brier score and
  precision@10. All are reported on all roads and on **onset** cases (roads free-flowing at forecast time), and
  compared with persistence ("congested now → congested later") and historical frequency.

## 5. Results

### 5.1 Forecast accuracy (METR-LA test, shared `eval`)

MAE / RMSE (mph) / MAPE.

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

### 5.2 Congestion prediction

**Shared `eval`**: F1 at p ≥ 0.5; precision@10 averaged over all issue times, nights included.

| Model | 15 min PR-AUC / AUROC / F1 / P@10 | 60 min PR-AUC / AUROC / F1 / P@10 |
| --- | --- | --- |
| Graph WaveNet | 0.899 / 0.977 / 0.853 / 0.557 | 0.786 / 0.949 / 0.764 / 0.500 |
| STGCN | 0.893 / 0.976 / 0.851 / 0.556 | 0.778 / 0.947 / 0.760 / 0.499 |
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

### 5.4 Risk map example

`risk_map.html` colours each sensor by its congestion probability 30 minutes ahead and rings the 10 highest-risk
roads in black:

- STGCN, issued 2012-06-15 17:00: **10 of the top 10** became congested.
- Graph WaveNet, issued 2012-06-21 17:00: **9 of the top 10** became congested.

A single map is an illustration. The precision@10 values in §5.2 are the evidence.

## 6. Limitations

- One training run per model (single seed): no confidence intervals on the metrics.
- Graph WaveNet / STGCN use paper defaults; no hyperparameter search.
- METR-LA is from 2012 Los Angeles; the models do not transfer to Baku without data from there.
- The congestion threshold is a modelling choice, not an official definition.
- Missing data is only masked, not imputed; about 6% of time steps have all sensors missing.
- PEMS-BAY and Baku-Sim not trained yet (PEMS-BAY needs a fix in the ETL: its distance file has no header).
