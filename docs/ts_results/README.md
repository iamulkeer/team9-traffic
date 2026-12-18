# Part 3 results: time-series forecasting

Test-set results of LSTM, GRU, Transformer and PatchTST on METR-LA and PEMS-BAY, next to the baselines.
A summary with conclusions is in the [main README](../../README.md#part-3-time-series-forecasting-ts).

| File (in `metr-la/` and `pems-bay/`) | Content |
|---|---|
| `comparison.md`, `comparison.csv` | main comparison table |
| `comparison_full.csv` | every metric, model and horizon (15, 30, 45, 60 min) |
| `analysis.csv` | errors at each horizon on free and congested roads, and new jams found (onset recall and precision) |
| `significance.csv` | MAE differences with 95% intervals (bootstrap over test days) |
| `training/<model>.json` | loss and validation scores per epoch |
| `figures/` | graphs, see below |

## METR-LA

![Metrics by horizon](metr-la/figures/03_metrics_by_horizon.png)
![Error analysis](metr-la/figures/04_error_analysis.png)
![Training curves](metr-la/figures/02_training_curves.png)

## PEMS-BAY

![Metrics by horizon](pems-bay/figures/03_metrics_by_horizon.png)
![Error analysis](pems-bay/figures/04_error_analysis.png)
![Training curves](pems-bay/figures/02_training_curves.png)

## Not in Git

The forecasts (`forecast.parquet`, `ts_forecast.parquet`, 178 to 736 MB each) and the trained weights (`best.pt`) are either
too large for GitHub or excluded by the team rules in `.gitignore`. Ask the owner of Part 3 for a copy.
With the data and trained weights (`checkpoints/ts/`) and the baselines (`make baselines`) in place, this recreates the forecasts without training again:

```bash
python -m ts.train --dataset metr-la --model patchtst --epochs 20 --resume   # use the original number of epochs
make ts-report ts-plots DATASET=metr-la
```

Original epochs: 20 on METR-LA (Transformer 10), 10 on PEMS-BAY.
