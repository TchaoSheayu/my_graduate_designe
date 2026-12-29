"""Run the registered holdout experiments after committing selection."""
from concurrent.futures import ProcessPoolExecutor
import json

import pandas as pd

from scripts.run_test import DATES, experiment
from src.features import build_dataset, next_day_features
from .search import HERE, FROZEN, VAL, verify, digest, save, evaluate, dump

OUT = HERE/"holdout"
SEEDS = (42, 101, 202, 303, 404)
MEASURES = ["mae","open_mae","peak_mae","mean_minutes","breakfast","lunch","dinner",
            "breakfast_mae","lunch_mae","dinner_mae"]


def locked():
    for line in (HERE/"selection.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        if digest(HERE/name) != expected:
            raise ValueError(name)
    return json.loads((VAL/"selected.json").read_text())["params"]


def inputs(flow, cal, data):
    days = {}
    for d in DATES:
        x = next_day_features(flow[flow.date < d], cal[cal.date <= d], d)
        pd.testing.assert_frame_equal(x, data.loc[data.date == d, x.columns].reset_index(drop=True))
        days[d] = x
    return days


def job(item):
    seed, scenario = item
    key = f"{seed}_{scenario}"
    flow = pd.read_csv(FROZEN/f"{key}.csv")
    cal = pd.read_csv(FROZEN/"calendar.csv")
    data = build_dataset(flow, cal)
    if seed == 42 and scenario == "on":
        valid = pd.read_csv(VAL/"predictions.csv").query("candidate == 1")
        if not valid.datetime.tolist() == data.loc[data.split=="validation","datetime"].tolist():
            raise ValueError("unaligned validation")
    save(OUT/"features", key, data)
    days = inputs(flow, cal, data)
    params = locked()
    frames = []
    for mode in (["rolling","fixed"] if seed == 42 else ["rolling"]):
        f = experiment(data, days, params, mode)
        frames.append(f.assign(seed=seed, scenario=scenario))
    return pd.concat(frames, ignore_index=True)


def gains(table):
    keys = ["seed","scenario","mode","scope"]
    rows = []
    for key, group in table.groupby(keys):
        by = group.set_index("scheme")
        for before, after in ("AB","BC","AC"):
            row = dict(zip(keys, key), contrast=before+"-"+after)
            for metric in MEASURES:
                base = by.loc[before,metric]
                diff = base - by.loc[after,metric]
                row[metric] = diff
                row[metric+"_pct"] = 100*diff/base if base else None
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(table, group, columns):
    long = table.melt(id_vars=group, value_vars=columns, var_name="metric")
    return long.groupby(group+["metric"]).value.agg(["count","mean","std","min","max"]).reset_index()


def main():
    verify()
    params = locked()
    (OUT/"features").mkdir(parents=True, exist_ok=False)
    tasks = [(seed, flag) for seed in SEEDS for flag in ("on","off")]
    dump(OUT/"config.json",dict(selection="0d35adb", params=params, tasks=tasks,
         dates=DATES.tolist(), selection_sha=digest(HERE/"selection.sha256"),
         fixed_seed=42, source="公开统计参考的模拟客流人次"))
    with ProcessPoolExecutor(max_workers=6) as pool:
        full = pd.concat(pool.map(job, tasks), ignore_index=True)
    keys = ["seed","scenario","mode"]
    save(OUT,"predictions",full)
    save(OUT,"rounds",full[keys+["date","train_end","train_n","history_end"]].drop_duplicates())
    scores, daily = [], []
    for key, f in full.groupby(keys):
        rows, days = evaluate(f)
        scores.extend(dict(zip(keys,key), **row) for row in rows)
        daily.extend(dict(zip(keys,key), **row) for row in days)
    table = pd.DataFrame(scores)
    save(OUT,"metrics",table)
    save(OUT,"daily",daily)
    change = gains(table)
    save(OUT,"gains",change)
    rolling = table[table["mode"]=="rolling"]
    delta = change[change["mode"]=="rolling"]
    save(OUT,"stability",summarize(rolling, ["scenario","scope","scheme"],
                                  MEASURES+["bias","breakfast_bias","lunch_bias","dinner_bias"]))
    save(OUT,"gain_stability",summarize(delta, ["scenario","scope","contrast"], MEASURES))
    paired = delta[delta.contrast=="B-C"].set_index(["seed","scope","scenario"])[MEASURES]
    effect = (paired.xs("on",level="scenario")-paired.xs("off",level="scenario")).reset_index()
    save(OUT,"paired",effect)
    save(OUT,"paired_summary",summarize(effect, ["scope"], MEASURES))
    print(len(full), "aligned rows",len(table),"metrics",len(daily),"daily")


if __name__ == "__main__":
    main()
