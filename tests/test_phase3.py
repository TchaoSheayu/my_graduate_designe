import json
import numpy as np
import pandas as pd
import pytest

from config import ROOT
from scripts.run_validation import DATES, GRID, OUT, load_data, one_day
from src.baseline import baseline, people
from src.evaluation import align, metrics
from src.features import _compute, model_inputs
from src.model import predict_day

data = load_data()
day = data[data.date == DATES[0]]


def test_baseline():
    last = data[data.date == "2025-11-25"]
    np.testing.assert_array_equal(baseline(day), last.passenger_count)


def test_inputs():
    expected = "time_slot weekday is_weekend lag_1d lag_7d lag_14d rolling_mean_3d rolling_mean_7d rolling_mean_14d".split()
    assert list(model_inputs(day, "B")) == expected
    assert list(model_inputs(day, "C")) == expected + "is_exam_week is_holiday is_event_day is_school_day".split()


def test_cutoff_and_holdout():
    assert data.date.max() == "2025-12-15" and len(data) == 4416
    with pytest.raises(ValueError, match="验证期"):
        one_day(data, "2025-12-16", GRID[0])
    with pytest.raises(ValueError, match="训练截止"):
        predict_day(data, day, "B", GRID[0])


def test_rounding_and_closure():
    values = np.full(48, 2.5)
    values[13] = -4
    result = people(day, values).to_numpy()
    assert (result[:12] == 0).all() and (result[44:] == 0).all()
    assert result[12:14].tolist() == [3, 0] and result[43] == 3


def test_timestamp_join():
    base = baseline(day)
    aligned = align(day, {"A": base.iloc[::-1]})
    np.testing.assert_array_equal(aligned.A, base)
    with pytest.raises(ValueError):
        align(day, {"A": base.iloc[1:]})


def test_metrics_by_hand():
    # 早餐并列取最早，午餐预测提前一小时，晚餐预测推迟半小时。
    sample = day.copy()
    y, p = np.zeros(48), np.zeros(48)
    y[[14, 15, 24, 36]] = [4, 4, 6, 8]
    p[[15, 22, 37, 40]] = [4, 3, 8, 1]
    sample["passenger_count"], sample["P"] = y, p
    m = metrics(sample, "P")
    assert m["mae"] == 30/48 and m["open_mae"] == 30/32
    assert m["peak_mae"] == 29/12 and m["bias"] == -7/12
    assert [m[k] for k in ("breakfast", "lunch", "dinner", "mean_minutes")] == [30, 60, 30, 40]
    sample["P"] = 0
    assert metrics(sample, "P")["breakfast_pred_zero"] == 1


def test_change_raw_future():
    target = "2025-12-08"
    raw = pd.read_csv(ROOT / "data/raw/passenger_flow.csv", nrows=106*48)
    cal = pd.read_csv(ROOT / "data/raw/calendar.csv", nrows=106)
    raw.loc[(raw.date >= target) & raw.time_slot.between(12, 43), "passenger_count"] += 999
    mutated = _compute(raw, cal).assign(passenger_count=raw.passenger_count).iloc[14*48:]
    before = one_day(data, target, GRID[0])
    after = one_day(mutated, target, GRID[0])
    assert not before.passenger_count.equals(after.passenger_count)
    pd.testing.assert_frame_equal(before[list("ABC")], after[list("ABC")])


def test_saved_predictions():
    saved = pd.read_csv(OUT / "predictions.csv")
    assert len(saved) == 8*672
    assert set(saved.candidate) == set(range(1, 9))
    for _, group in saved.groupby("candidate"):
        assert group.datetime.tolist() == data.loc[data.split == "validation", "datetime"].tolist()
        assert (group.train_end < group.date).all()
        assert group.groupby("date").train_n.first().tolist() == list(range(3744, 4416, 48))
        assert group.groupby("date").size().eq(48).all()
        assert group.is_exam_week.sum() == 240
        for s in "ABC":
            assert group[s].ge(0).all() and group[s].dtype.kind == "i"
            assert group.loc[~group.time_slot.between(12, 43), s].eq(0).all()


def test_selection_from_raw():
    selected = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
    trials = []
    for i, frame in pd.read_csv(OUT / "predictions.csv").groupby("candidate"):
        score = sum(abs(frame[s] - frame.passenger_count).sum() for s in "BC") / 1344
        params = GRID[i-1]
        trials.append((score, params["max_depth"], params["n_estimators"], params["learning_rate"], i))
    best = min(trials)
    assert selected["candidate"] == best[-1]
    assert selected["params"] == GRID[best[-1]-1]
    assert selected["joint_mae"] == pytest.approx(best[0])
