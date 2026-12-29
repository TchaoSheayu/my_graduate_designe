from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.features import build_dataset, model_inputs, next_day_features
from src.validator import validate
from v2.demo import fixture
from v2.generator import Settings, calendar, generate_flow
from v2.similarity import audit_split, compare, describe, peak


def test_compatibility():
    cal = calendar()
    f = generate_flow(cal)
    assert len(cal) == 120 and f.shape == (5760, 6)
    assert not validate(f, cal)
    assert f.groupby("date").size().eq(48).all()
    assert f.data_source.eq("模拟").all()
    assert f.loc[~f.time_slot.between(12, 43), "passenger_count"].eq(0).all()
    dataset = build_dataset(f, cal)
    assert dataset.split.value_counts().to_dict() == dict(train=3744, validation=672, test=672)
    day = next_day_features(f.iloc[:-48], cal, cal.date.iloc[-1])
    for key, n in (("B", 9), ("C", 13)):
        assert model_inputs(day, key).shape == (48, n)
        pd.testing.assert_frame_equal(model_inputs(day, key),
                                      model_inputs(dataset.tail(48), key).reset_index(drop=True))


def test_replay():
    cal = calendar()
    f = generate_flow(cal)
    pd.testing.assert_frame_equal(f, generate_flow(cal))
    assert not f.equals(generate_flow(cal, Settings(seed=43)))


def test_no_effects_and_isolated_rng():
    cal = calendar()
    off = Settings(factors=(1.02, .98, 1.01))
    base = generate_flow(cal, off)
    assert base.equals(generate_flow(cal))
    changed = generate_flow(cal, replace(off, effects=True))
    ordinary = base.date.isin(cal.loc[cal.day_type.isin(["周末", "教学日"]), "date"])
    assert base[ordinary].equals(changed[ordinary])
    assert not base[~ordinary].equals(changed[~ordinary])


def test_conservation():
    p = replace(Settings().weekday, sigma=0)
    q = replace(Settings().weekend, sigma=0)
    cal = calendar()
    flow = generate_flow(cal, Settings(weekday=p, weekend=q))
    totals = flow.groupby("date").passenger_count.sum()
    np.testing.assert_array_equal(totals, np.where(cal.is_weekend, q.mean, p.mean))


@pytest.mark.parametrize("change", [dict(widths=(1, 0, 1)), dict(sigma=-1),
                                     dict(shares=(.1, .2, .3)), dict(centers=(0, 1, 2))])
def test_invalid_profile(change):
    with pytest.raises(ValueError):
        generate_flow(calendar(), Settings(weekday=replace(Settings().weekday, **change)))


def test_reject_excess_effects():
    with pytest.raises(ValueError):
        generate_flow(calendar(), Settings(effects=True, factors=(2, 1, 1)))


def example():
    return fixture().rename(columns={"example_count": "passenger_count"})


def test_hand_values():
    f = example()
    desc = describe(f)
    # 三角形面积为 360、1000、640。周末总量为 1500。
    assert desc.weekday_mean == 2000 and desc.weekend_mean == 1500
    assert desc.weekend_ratio == .75 and desc.all_median == 2000
    assert desc.all_q25 == 1500 and desc.all_q75 == 2000
    assert desc.all_std == pytest.approx(np.std([2000]*20 + [1500]*8, ddof=1))
    assert desc.all_lunch_share == .5 and desc.all_slot24 == .1
    assert desc.all_lunch_peak == 720 and desc.all_lunch_width == 90
    assert desc.corr7 == pytest.approx(1) and desc.pairs7 == 21
    assert desc.filter(regex="^all_slot").sum() == pytest.approx(1)


def test_peak_rules():
    assert peak(np.array([8, 10, 7, 10]), 12) == (390, 60)
    assert np.isnan(peak(np.zeros(4), 12)).all()


def test_unknown_slots_and_exact_week():
    f = example().drop(index=10)
    f = f[f.date != "2024-01-09"].copy()
    f.loc[96, "passenger_count"] = np.nan
    d = describe(f)
    assert (d.missing, d.excluded, d.all_days) == (50, 3, 25)
    assert d.pairs7 == 17 and d.weekday_mean == 2000


def test_no_coverage():
    with pytest.raises(ValueError):
        describe(example().iloc[:47])


def test_outside():
    f = example().iloc[:48].copy()
    f.loc[0, "passenger_count"] = 10
    d = describe(f)
    assert d.outside == 10 and d.mean24h == 2010 and d.all_mean == 2000
    assert np.isnan(d.weekend_ratio) and np.isnan(d.corr7)


@pytest.mark.parametrize("bad", [-1, np.inf, .5])
def test_bad_counts(bad):
    f = example().astype({"passenger_count": float})
    f.loc[0, "passenger_count"] = bad
    with pytest.raises(ValueError):
        describe(f)


def test_duplicate_or_mixed_site():
    f = example()
    with pytest.raises(ValueError):
        describe(pd.concat([f, f]))
    with pytest.raises(ValueError):
        describe(f.assign(site_id=f.time_slot))


def test_distribution_distance():
    f = example()
    assert compare(f, f).loc["all_TV", "delta"] == 0
    a = f.assign(passenger_count=(f.time_slot == 20).astype(int))
    b = f.assign(passenger_count=(f.time_slot == 21).astype(int))
    assert compare(a, b).loc["all_TV", "delta"] == 1
    assert np.isnan(describe(f.assign(passenger_count=0)).all_lunch_peak)


def test_time_split_support():
    audit = audit_split(example(), "2024-01-22")
    assert audit.loc["calibration"].tolist() == [21, 15, 6, 14]
    assert audit.loc["holdout"].tolist() == [7, 5, 2, 0]


def test_optional_weights():
    curves = tuple((1,) + (0,) * n for n in (7, 9, 13))
    p = replace(Settings().weekday, curves=curves, jitter=0)
    f = generate_flow(calendar(), Settings(weekday=p, weekend=p))
    assert set(f.loc[f.passenger_count > 0, "time_slot"]) == {12, 20, 30}
    with pytest.raises(ValueError):
        generate_flow(calendar(), Settings(weekday=replace(p, curves=((np.nan,)*8, *curves[1:]))))
