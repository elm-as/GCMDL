"""A feature that defines a target must never be an input of the model that predicts it."""

from src.feature_engineering.encoder import (
    ENGINEERED_FEATURE_COLUMNS,
    TASK_EXCLUDED_FEATURES,
    expand_importances,
    task_feature_indices,
)
import numpy as np


def test_turnover_task_withholds_every_volume_feature():
    used = {ENGINEERED_FEATURE_COLUMNS[i] for i in task_feature_indices(ENGINEERED_FEATURE_COLUMNS, "turnover")}
    assert "turnover_ratio" not in used
    assert "log_volume_24h" not in used
    assert "volume_to_fdv_ratio" not in used
    assert "amihud_illiquidity_proxy" not in used


def test_tail_risk_task_withholds_drawdown_depth():
    used = {ENGINEERED_FEATURE_COLUMNS[i] for i in task_feature_indices(ENGINEERED_FEATURE_COLUMNS, "tail_risk")}
    assert "ath_drawdown_depth" not in used
    assert len(used) == len(ENGINEERED_FEATURE_COLUMNS) - len(TASK_EXCLUDED_FEATURES["tail_risk"])


def test_withheld_features_get_zero_importance():
    cols = task_feature_indices(ENGINEERED_FEATURE_COLUMNS, "turnover")
    full = expand_importances(np.ones(len(cols)), cols, len(ENGINEERED_FEATURE_COLUMNS))
    assert full[ENGINEERED_FEATURE_COLUMNS.index("turnover_ratio")] == 0.0
    assert full.sum() == len(cols)
