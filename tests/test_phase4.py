import json
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor

from config import ROOT
from scripts.run_test import OUT, DATES, experiment
from src.features import FEATURES_C

data = pd.read_csv(ROOT / "data/processed/features.csv")
truth = data[data.split == "test"].reset_index(drop=True)
frozen = json.loads((ROOT / "results/validation/selected.json").read_text(encoding="utf-8"))


def read(mode):
    return pd.read_csv(OUT / mode / "predictions.csv")


@pytest.mark.parametrize("mode", ["fixed", "rolling"])
def test_alignment(mode):
    df = read(mode)
    dates = pd.date_range("2025-12-16", periods=672, freq="30min")
    assert df.datetime.tolist() == dates.strftime("%Y-%m-%d %H:%M:%S").tolist()
    assert df.groupby("date").size().tolist() == [48]*14
    assert df.is_exam_week.sum() == 336
    pd.testing.assert_frame_equal(df[["datetime","passenger_count","is_exam_week"]],
                                  truth[["datetime","passenger_count","is_exam_week"]])
    np.testing.assert_array_equal(df.A, truth.lag_7d)
    assert df[list("ABC")].ge(0).all().all()
    assert df.loc[~df.time_slot.between(12,43), list("ABC")].eq(0).all().all()
    assert json.loads((OUT / mode / "config.json").read_text(encoding="utf-8"))["frozen"] == frozen


@pytest.mark.parametrize("mode", ["fixed", "rolling"])
def test_cutoffs(mode):
    df = read(mode)
    for i, (d, g) in enumerate(df.groupby("date")):
        yesterday = (pd.Timestamp(d)-pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        assert g.history_end.eq(yesterday).all()
        assert g.train_end.eq("2025-12-15" if mode=="fixed" else yesterday).all()
        assert g.train_n.eq(4416 if mode=="fixed" else 4416+i*48).all()


def test_fixed_refit_count_and_future(monkeypatch):
    calls = []
    fit = GradientBoostingRegressor.fit

    def traced(self, x, y):
        calls.append((x.shape, data.date.loc[x.index].max()))
        return fit(self, x, y)

    monkeypatch.setattr(GradientBoostingRegressor, "fit", traced)
    days = {d: g[["date","datetime",*FEATURES_C]] for d,g in truth.groupby("date")}
    altered = data.copy()
    altered.loc[altered.date >= DATES[0], "passenger_count"] += 999
    result = experiment(altered, days, frozen["params"], "fixed")
    assert calls == [((4416,9),"2025-12-15"), ((4416,13),"2025-12-15")]
    pd.testing.assert_frame_equal(result[list("ABC")], read("fixed")[list("ABC")])
    pd.testing.assert_frame_equal(result[list("ABC")].head(48), read("rolling")[list("ABC")].head(48))


@pytest.mark.parametrize("mode", ["fixed", "rolling"])
def test_independent_metrics(mode):
    frame = read(mode)
    for row in pd.read_csv(OUT / mode / "metrics.csv").itertuples():
        part = frame if row.scope == "all" else frame[frame.date.between("2025-12-22","2025-12-28")]
        diff = part[row.scheme] - part.passenger_count
        peak = diff[part.time_slot.isin([14,15,16,17,22,23,24,25,34,35,36,37])]
        assert len(part) == row.n
        assert row.mae == pytest.approx(abs(diff).mean())
        assert row.open_mae == pytest.approx(abs(diff[part.time_slot.between(12,43)]).mean())
        assert row.peak_mae == pytest.approx(abs(peak).mean())
        assert row.bias == pytest.approx(peak.mean())
        meals = []
        for start,end in [(12,19),(20,29),(30,43)]:
            errors = []
            for _, group in part[part.time_slot.between(start,end)].groupby("date"):
                errors.append(abs(group[row.scheme].idxmax()-group.passenger_count.idxmax())*30)
            meals.append(np.mean(errors))
        np.testing.assert_allclose(meals, [row.breakfast,row.lunch,row.dinner])
        assert row.mean_minutes == pytest.approx(np.mean(meals))


def test_cases_and_figures():
    paths = list(OUT.rglob("*.svg"))
    assert len(paths) == 10
    for path in paths:
        ElementTree.parse(path)
    for mode in ("fixed","rolling"):
        folder = OUT / mode / "cases"
        assert len(pd.read_csv(folder / "peaks.csv")) == 12
        assert len(pd.read_csv(folder / "curves.csv")) == 192
