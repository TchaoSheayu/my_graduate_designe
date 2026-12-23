import hashlib
import json

import pandas as pd
import pytest

from config import ROOT
from src.analysis import summarize
from src.simulator import calendar, generate_flow
from src.validator import validate


def read(path):
    return pd.read_csv(ROOT / "data" / path)


cal = read("raw/calendar.csv")
flow = read("raw/passenger_flow.csv")


def test_calendar():
    assert len(cal) == 120
    assert (cal.date.iloc[0], cal.date.iloc[-1]) == ("2025-09-01", "2025-12-29")
    pd.testing.assert_frame_equal(cal, calendar())


def test_exam_split():
    assert [s.is_exam_week.sum() for s in (cal[:92], cal[92:106], cal[106:])] == [7, 5, 7]


def test_full_days():
    assert len(flow) == 5760 and flow.groupby("date").size().eq(48).all()
    assert validate(flow, cal) == []


def test_replay():
    pd.testing.assert_frame_equal(flow, generate_flow(cal))


def test_closed():
    assert flow.loc[~flow.time_slot.between(12, 43), "passenger_count"].eq(0).all()


def test_hashes():
    info = json.loads((ROOT / "results/configs/simulation.json").read_text(encoding="utf-8"))
    for name in ("calendar.csv", "passenger_flow.csv"):
        assert hashlib.sha256((ROOT / "data/raw" / name).read_bytes()).hexdigest() == info["sha256"][name]


@pytest.mark.parametrize("file,expected", [
    ("normal", []), ("missing", ["缺失值", "11:30"]),
    ("abnormal", ["重复时间", "非法日期", "非负整数"])])
def test_samples(file, expected):
    errors = validate(read(f"samples/{file}.csv"), read("samples/calendar.csv"))
    assert bool(errors) == bool(expected)
    assert all(item in str(errors) for item in expected)


@pytest.mark.parametrize("value", [-1, 2.5, "abc", float("inf")])
def test_invalid_count(value):
    sample = flow.head(48).astype({"passenger_count": object})
    sample.loc[12, "passenger_count"] = value
    assert "非负整数" in str(validate(sample, cal.head(1)))


def test_missing_column():
    assert "缺少字段" in str(validate(flow.drop(columns="time"), cal))


def test_bad_calendar():
    assert validate(flow, cal.drop(index=50))


def test_summary():
    summary, peaks = summarize(flow, cal)
    assert summary["天数"].tolist() == [86, 34, 63, 19]
    assert len(peaks) == (120 + 63 + 19) * 3
    assert summary.iloc[:2]["总人次"].sum() == flow.passenger_count.sum()
    assert summary.iloc[0]["日均人次"] > summary.iloc[1]["日均人次"]
    for key, sign in zip(["早餐", "午餐", "晚餐"], [1, -1, 1]):
        values = summary[key + "平均分钟"]
        assert (values[3] - values[2]) * sign > 0
