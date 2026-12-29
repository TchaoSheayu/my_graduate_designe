import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from v2.experiments.search import VAL, FROZEN, selection_data, verify, GRID, ORDER
from v2.experiments.run import OUT, SEEDS, locked, DATES
from src.features import next_day_features


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def test_locked_grid_and_cutoff():
    verify()
    params = locked()
    data = selection_data()
    assert len(data)==4416 and data.date.max()=="2025-12-15"
    assert len(GRID)==8 and params==GRID[0]
    pred = pd.read_csv(VAL/"predictions.csv")
    assert len(pred)==5376 and pred.date.max()<DATES[0]
    assert (pred.train_end<pred.date).all()
    rank = pd.read_csv(VAL/"ranking.csv")
    assert rank.equals(rank.sort_values(ORDER))
    for row in rank.itertuples():
        part = pred[pred.candidate==row.candidate]
        assert len(part)==672
        for letter in "BC":
            assert abs(part[letter]-part.passenger_count).mean()==pytest.approx(getattr(row,letter))
        assert (row.B+row.C)/2 == pytest.approx(row.joint_mae)
    assert locked()==json.loads((OUT/"config.json").read_text(encoding="utf8"))["params"]


@pytest.mark.parametrize("seed",SEEDS)
def test_inputs_rounds_and_outputs(seed):
    predictions = read("predictions")
    for flag in ("on","off"):
        src = pd.read_csv(FROZEN/f"{seed}_{flag}.csv")
        feat = pd.read_csv(OUT/f"features/{seed}_{flag}.csv")
        assert len(feat)==5088 and feat.datetime.tolist()==src.datetime.tolist()[672:]
        for n in (1,7,14):
            np.testing.assert_array_equal(feat[f"lag_{n}d"],src.passenger_count.shift(48*n).iloc[672:])
        for n in (3,7,14):
            rolling = sum(src.passenger_count.shift(48*j) for j in range(1,n+1))/n
            np.testing.assert_allclose(feat[f"rolling_mean_{n}d"],rolling.iloc[672:])
        part = predictions[(predictions.seed==seed)&(predictions.scenario==flag)]
        assert len(part)==672*(2 if seed==42 else 1)
        for mode,g in part.groupby("mode"):
            assert g.datetime.tolist()==src.datetime.tolist()[-672:]
            assert g.passenger_count.tolist()==src.passenger_count.tolist()[-672:]
            assert g.A.tolist()==src.passenger_count.shift(336).tolist()[-672:]
            assert (g[["A","B","C"]]>=0).all().all()
            assert (g.loc[~g.time_slot.between(12,43),["A","B","C"]]==0).all().all()
            for i,(_,day) in enumerate(g.groupby("date")):
                previous = (pd.Timestamp(DATES[i])-pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                assert day.history_end.eq(previous).all()
                assert day.train_end.eq(previous if mode=="rolling" else "2025-12-15").all()
                assert day.train_n.eq(4416+(48*i if mode=="rolling" else 0)).all()
        if seed==42:
            first = part[part.date==DATES[0]]
            assert first[["A","B","C"]].values[:48].tolist()==first[["A","B","C"]].values[48:].tolist()


def test_target_and_future_mutation():
    cal = pd.read_csv(FROZEN/"calendar.csv")
    src = pd.read_csv(FROZEN/"42_on.csv")
    feat = pd.read_csv(OUT/"features/42_on.csv")
    for target in DATES:
        changed = src.copy()
        changed.loc[changed.date>=target,"passenger_count"] = 9999
        x = next_day_features(changed[changed.date<target],cal[cal.date<=target],target)
        np.testing.assert_allclose(x.select_dtypes("number"),
                                   feat.loc[feat.date==target,x.columns].select_dtypes("number"))


def test_rescore_all_runs():
    pred = read("predictions")
    scores = read("metrics")
    daily = read("daily")
    assert (len(pred),len(scores),len(daily),len(read("rounds")))==(8064,72,504,168)
    for row in pd.concat([scores,daily]).itertuples():
        f = pred[(pred.seed==row.seed)&(pred.scenario==row.scenario)&(pred["mode"]==row.mode)]
        if pd.notna(row.date):
            f=f[f.date==row.date]
        elif row.scope=="exam":
            f=f[f.date.between("2025-12-22","2025-12-28")]
        y=f.passenger_count.to_numpy().reshape(-1,48)
        p=f[row.scheme].to_numpy().reshape(-1,48)
        err=p-y
        high=err[:,[14,15,16,17,22,23,24,25,34,35,36,37]]
        assert row.n==len(f)
        assert (row.mae,row.open_mae,row.peak_mae,row.bias)==pytest.approx(
            (abs(err).mean(),abs(err[:,12:44]).mean(),abs(high).mean(),high.mean()))
        times=[]
        for name,a,b in [("breakfast",12,20),("lunch",20,30),("dinner",30,44)]:
            assert getattr(row,name+"_mae")==pytest.approx(abs(err[:,a:b]).mean())
            assert getattr(row,name+"_bias")==pytest.approx(err[:,a:b].mean())
            time=30*abs(y[:,a:b].argmax(1)-p[:,a:b].argmax(1)).mean()
            assert getattr(row,name)==pytest.approx(time)
            times.append(time)
        assert row.mean_minutes==pytest.approx(np.mean(times))


def test_paired_stats_and_cases():
    scores=read("metrics").query("mode=='rolling'")
    for scope in ["all","exam"]:
        part=scores[scores.scope==scope].pivot(index="seed",columns=["scenario","scheme"],values="mae")
        effect=(part.on.B-part.on.C)-(part.off.B-part.off.C)
        summary=read("paired_summary").query("scope==@scope and metric=='mae'").iloc[0]
        np.testing.assert_allclose(summary[["mean","std","min","max"]].astype(float),
                                   [effect.mean(),effect.std(ddof=1),effect.min(),effect.max()])
    assert read("case_curves").date.nunique()==4
    charts=list((OUT/"figures").glob("*.svg"))
    assert len(charts)==9
    for f in charts:
        ET.parse(f)
