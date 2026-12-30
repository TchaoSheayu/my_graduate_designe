"""Run from the repository root. Existing output directories are never reused."""
import argparse
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn

from src.evaluation import MEALS
from src.features import RANGES, build_dataset
from src.validator import validate
from v2.experiments.run import OUT, locked, inputs, experiment
from v2.experiments.search import FROZEN, HERE, ROOT, verify, evaluate, save, dump, digest

BASE = Path(__file__).parent
CFG = json.loads((BASE/"config.json").read_text())
RESULTS = BASE/"results"
KEY = ["seed", "scenario"]
LO, HI = MEALS["lunch"]


def require(test, reason):
    if not test:
        raise ValueError(reason)


def verify_inputs():
    verify()
    manifest = (HERE/"experiment.sha256").read_text().splitlines()
    require(len(manifest)==49, "experiment manifest")
    for entry in manifest:
        expected, path = entry.split("  ")
        raw = (ROOT/path).read_bytes()
        # The 7.3 manifest uses Git LF bytes for text, raw bytes for CSV.
        if not path.endswith(".csv"):
            raw = raw.replace(b"\r\n",b"\n")
        require(sha256(raw).hexdigest()==expected, path)
    require(locked()==CFG["params"], "parameter drift")
    require({k:list(v) for k,v in RANGES.items()}==CFG["ranges"], "date drift")
    require([LO,HI]==CFG["lunch_slots"] and CFG["minutes_per_slot"]==30, "slot drift")
    print("49 original experiment hashes matched", flush=True)


def move(values, step):
    """Scatter into an empty meal vector. Never wrap around at either edge."""
    x = np.asarray(values)
    require(step in (-1,0,1) and x.shape==(HI-LO,) and
            np.issubdtype(x.dtype,np.integer) and (x>=0).all(), "invalid meal")
    target = np.arange(len(x))+step
    clipped = np.clip(target,0,len(x)-1)
    shifted = np.zeros(len(x),dtype=np.int64)
    np.add.at(shifted,clipped,x)
    return shifted, int(x[target!=clipped].sum())


def shift(flow, cal, step):
    errors = validate(flow,cal)
    require(not errors, errors)
    before = flow.passenger_count.to_numpy().reshape(-1,48)
    after = before.copy()
    rows = []
    exam = cal[CFG["exam_flag"]].eq(1).to_numpy()
    for i in np.flatnonzero(exam):
        x = before[i,LO:HI]
        y, blocked = move(x,step)
        after[i,LO:HI] = y
        total = int(x.sum())
        a = int(x.argmax()+LO) if total else np.nan
        b = int(y.argmax()+LO) if total else np.nan
        rows.append(dict(date=cal.date.iloc[i],total=total,old_peak_slot=a,new_peak_slot=b,
                         actual_minutes=(b-a)*30,blocked=blocked,
                         boundary_after=y[0 if step<0 else -1] if step else 0,
                         center_minutes=30*np.dot(y-x,np.arange(len(x)))/total if total else np.nan))
    require(np.array_equal(before[~exam],after[~exam]),"non-exam drift")
    require(np.array_equal(before.sum(1),after.sum(1)),"daily totals")
    for a,b in MEALS.values():
        require(np.array_equal(before[:,a:b].sum(1),after[:,a:b].sum(1)),"meal totals")
    return flow.assign(passenger_count=after.ravel()), pd.DataFrame(rows)


def trial(item):
    seed, scenario = item
    source = pd.read_csv(FROZEN/f"{seed}_on.csv")
    cal = pd.read_csv(FROZEN/"calendar.csv")
    flow,audit = shift(source,cal,CFG["shift_slots"][scenario])
    data = build_dataset(flow,cal)
    days = inputs(flow,cal,data)
    if scenario=="S0":
        old = pd.read_csv(OUT/"predictions.csv")
        f = old.query("seed==@seed and scenario=='on' and mode=='rolling'").copy()
    else:
        f = experiment(data,days,locked(),"rolling")
    test = data[data.split=="test"]
    require(f.datetime.tolist()==test.datetime.tolist() and
            f.passenger_count.tolist()==test.passenger_count.tolist() and
            f.A.tolist()==test.lag_7d.tolist(), "prediction or baseline alignment")
    return f.assign(seed=seed,scenario=scenario),audit.assign(seed=seed,scenario=scenario)


def summarize(table, groups, gains=False):
    long = table.melt(id_vars=groups+["seed"],value_vars=CFG["metrics"],var_name="metric")
    g = long.groupby(groups+["metric"]).value
    stats = g.agg(["count","mean","std","min","max"])
    if gains:
        stats["improved"] = g.apply(lambda v:(v>0).sum())
        stats["tied"] = g.apply(lambda v:(v==0).sum())
        stats["worse"] = g.apply(lambda v:(v<0).sum())
    return stats.reset_index()


def report(out, full):
    summary,daily = [],[]
    for k,group in full.groupby(KEY):
        rows,days = evaluate(group)
        summary.extend(dict(zip(KEY,k),**row) for row in rows)
        daily.extend(dict(zip(KEY,k),**row) for row in days)
    scores = pd.DataFrame(summary)
    orig = pd.read_csv(OUT/"metrics.csv").query("mode=='rolling' and scenario=='on'")
    keys = ["seed","scope","scheme"]
    ref = orig.drop(columns=["mode","scenario"]).set_index(keys).sort_index()
    new = scores[scores.scenario=="S0"].drop(columns="scenario").set_index(keys).sort_index()
    pd.testing.assert_frame_equal(ref,new[ref.columns],rtol=1e-12,atol=1e-12)
    save(out,"metrics",scores)
    save(out,"daily",daily)
    save(out,"summary",summarize(scores,["scenario","scope","scheme"]))
    by = scores.set_index(KEY+["scope","scheme"])[CFG["metrics"]].copy()
    for col in ["bias","lunch_bias"]:
        by[col] = by[col].abs()
    diffs = []
    for a,b in ("AB","BC","AC"):
        diff = by.xs(a,level="scheme")-by.xs(b,level="scheme")
        diffs.append(diff.reset_index().assign(contrast=f"{a}-{b}"))
    gains = pd.concat(diffs,ignore_index=True)
    save(out,"gains",gains)
    save(out,"gain_summary",summarize(gains,["scenario","scope","contrast"],True))
    bc = gains[gains.contrast=="B-C"].set_index(["seed","scope","scenario"])[CFG["metrics"]]
    paired = pd.concat([(bc.xs(s,level="scenario")-bc.xs("S0",level="scenario"))
                        .reset_index().assign(scenario=s) for s in ["S1","S2"]])
    save(out,"paired",paired)
    save(out,"paired_summary",summarize(paired,["scenario","scope"],True))


def main(out):
    verify_inputs()
    out.mkdir(parents=True,exist_ok=False)
    items = [(seed,s) for seed in CFG["seeds"] for s in CFG["shift_slots"]]
    dump(out/"environment.json",dict(protocol="20529c6",python=platform.python_version(),
         numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
         params=locked(),config_sha=digest(BASE/"config.json"),source="V2.0 simulated on"))
    with ProcessPoolExecutor(max_workers=5) as pool:
        frames,audits = zip(*pool.map(trial,items))
    full = pd.concat(frames,ignore_index=True)
    save(out,"predictions",full)
    save(out,"rounds",full[KEY+["date","history_end","train_end","train_n"]].drop_duplicates())
    save(out,"shift_audit",pd.concat(audits))
    report(out,full)
    print("aligned rows",len(full),"S0 metrics match")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=RESULTS)
    main(parser.parse_args().out)
