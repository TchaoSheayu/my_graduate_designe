import json

import numpy as np
import pandas as pd
import pytest

from config import ROOT
from src.features import (FEATURES_B, FEATURES_C, build_dataset, model_inputs,
                          next_day_features)
from src.validator import extreme_warnings, validate

flow = pd.read_csv(ROOT / "data/raw/passenger_flow.csv")
cal = pd.read_csv(ROOT / "data/raw/calendar.csv")
data = build_dataset(flow, cal)


def test_warnings_preserve_data():
    sample = flow.head(48).copy()
    sample.loc[[14, 15], "passenger_count"] = [600, 601]
    assert extreme_warnings(sample).index.tolist() == [15]
    assert validate(sample, cal.head(1)) == []
    assert sample.loc[15, "passenger_count"] == 601


def test_calendar_keys():
    assert "缺校历" in str(validate(flow, cal.iloc[1:]))
    assert "缺客流" in str(validate(flow.iloc[48:], cal))
    assert "校历日期重复" in str(validate(flow, pd.concat([cal, cal.tail(1)])))


def test_split_boundaries():
    assert len(data) == 5088 and not data.isna().any().any()
    assert data.datetime.is_unique and data.datetime.is_monotonic_increasing
    assert data.groupby("date").size().eq(48).all()
    for name, first, last, count, exams in [
        ("train", "2025-09-15", "2025-12-01", 3744, 336),
        ("validation", "2025-12-02", "2025-12-15", 672, 240),
        ("test", "2025-12-16", "2025-12-29", 672, 336)]:
        group = data[data.split == name]
        assert (group.date.min(), group.date.max(), len(group), group.is_exam_week.sum()) == (
            first, last, count, exams)


def test_all_history_values_independent_matrix():
    # 独立按“日期 × 时段”切片核对全部5088条记录。
    matrix = flow.passenger_count.to_numpy().reshape(120, 48)
    for n in (1, 7, 14):
        np.testing.assert_array_equal(data[f"lag_{n}d"], matrix[14-n:120-n].ravel())
    for n in (3, 7, 14):
        expected = np.array([matrix[i-n:i].mean(axis=0) for i in range(14, 120)])
        np.testing.assert_allclose(data[f"rolling_mean_{n}d"], expected.ravel())


def test_whitelists():
    basic = ["time_slot", "weekday", "is_weekend", "lag_1d", "lag_7d", "lag_14d",
             "rolling_mean_3d", "rolling_mean_7d", "rolling_mean_14d"]
    assert list(model_inputs(data, "B")) == FEATURES_B == basic
    assert list(model_inputs(data, "C")) == FEATURES_C == basic + [
        "is_exam_week", "is_holiday", "is_event_day", "is_school_day"]
    pd.testing.assert_frame_equal(data[["weekday", "is_weekend", *FEATURES_C[9:]]],
        cal.iloc[14:].loc[cal.iloc[14:].index.repeat(48),
                          ["weekday", "is_weekend", *FEATURES_C[9:]]].reset_index(drop=True))


@pytest.mark.parametrize("target", ["2025-09-15", "2025-12-02", "2025-12-16", "2025-12-22"])
def test_future_perturbation(target):
    changed = flow.copy()
    mask = (changed.date >= target) & changed.time_slot.between(12, 43)
    changed.loc[mask, "passenger_count"] += 999
    other = build_dataset(changed, cal)
    visible = data.date <= target
    pd.testing.assert_frame_equal(data.loc[visible, FEATURES_C], other.loc[visible, FEATURES_C])
    # 正向检查：扰动生效，下一天才可见今天的变化。
    tomorrow = (pd.Timestamp(target) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    key = (data.date == tomorrow) & (data.time_slot == 24)
    assert (other.loc[key, "lag_1d"] - data.loc[key, "lag_1d"]).item() == 999


def test_every_day_without_target_counts():
    for target, expected in data.groupby("date"):
        actual = next_day_features(flow[flow.date < target], cal[cal.date <= target], target)
        assert list(actual) == ["datetime", "date", *FEATURES_C]
        pd.testing.assert_frame_equal(actual, expected[actual.columns].reset_index(drop=True))


def test_invalid_history():
    target = "2025-09-15"
    with pytest.raises(ValueError, match="14天"):
        next_day_features(flow.head(13*48), cal, target)
    with pytest.raises(ValueError, match="目标日"):
        next_day_features(flow, cal, target)
    with pytest.raises(ValueError, match="缺少时段"):
        next_day_features(flow.head(14*48-1), cal, target)
    with pytest.raises(ValueError, match="目标日校历"):
        next_day_features(flow.head(14*48), cal.head(14), target)


def test_saved_files():
    saved = pd.read_csv(ROOT / "data/processed/features.csv")
    pd.testing.assert_frame_equal(saved, data)
    cfg = json.loads((ROOT / "results/configs/splits.json").read_text(encoding="utf-8"))
    assert cfg["samples"] == {"train": 3744, "validation": 672, "test": 672}
    assert cfg["warmup_rows_excluded"] == 672
    assert cfg["B"] == FEATURES_B and cfg["C"] == FEATURES_C
