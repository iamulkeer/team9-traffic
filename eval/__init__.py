"""Shared evaluation. EVERY part computes metrics only through eval.forecast_metrics.

from eval import evaluate_forecast, evaluate_arrays
"""

from importlib import import_module

_EXPORTS = {
    "forecast_metrics": [
        "HORIZONS",
        "congestion_metrics",
        "evaluate_arrays",
        "evaluate_forecast",
        "get_targets",
        "horizon_metrics",
        "masked_mae",
        "masked_mape",
        "masked_rmse",
        "speed_to_pcong",
        "summary_table",
    ],
    "forecast_io": ["arrays_to_frame", "frame_to_arrays", "read_forecast", "write_forecast"],
}
_WHERE = {name: mod for mod, names in _EXPORTS.items() for name in names}
__all__ = list(_WHERE)


def __getattr__(name):  # lazy, so `python -m eval.forecast_metrics` works cleanly
    if name in _WHERE:
        return getattr(import_module(f".{_WHERE[name]}", __name__), name)
    raise AttributeError(name)
