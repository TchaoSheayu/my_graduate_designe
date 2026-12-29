"""Regenerate into a NEW directory only. No training or V1 writes."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import build_dataset, model_inputs, next_day_features
from src.validator import validate
from v2.generator import Profile, Settings, calendar, generate_flow
from v2.similarity import describe, peak

ROOT = Path(__file__).parent
P = json.loads((ROOT / "parameters.json").read_text(encoding="utf8"))
SEEDS = [P["primary_seed"], *P["additional_seeds"]]
MEALS = ("breakfast", "lunch", "dinner")
SHARES = np.array(P["table2_fifth"]) / sum(P["table2_fifth"])


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def neutral(cal, seed):
    def profile(key):
        return Profile(**P[key], **P["noise"], shares=tuple(SHARES))
    return generate_flow(cal, Settings(seed, profile("weekday"), profile("weekend")))


def paired(base, cal):
    result = base.copy()
    values = base.passenger_count.to_numpy().reshape(-1, 48).copy()
    for day, kind in enumerate(cal.day_type):
        if kind not in P["factor_percent"]:
            continue
        scaled = values[day] * P["factor_percent"][kind]
        integer, remainder = np.divmod(scaled, 100)
        extra = (scaled.sum() + 50) // 100 - integer.sum()
        integer[np.argsort(-remainder, kind="stable")[:extra]] += 1
        values[day] = integer
    result["passenger_count"] = values.ravel()
    return result


def swiss(path):
    info = P["zhaw"]
    require(hashlib.md5(path.read_bytes()).hexdigest() == info["md5"], "ZHAW version")
    df = pd.read_csv(path, sep=";", usecols=["shop_description", "transaction_id", "trans_date", "date"])
    df = df[df.shop_description == info["shop"]]
    require(not df.isna().any().any(), "missing transaction fields")
    require(df.groupby("transaction_id").trans_date.nunique().eq(1).all(), "ambiguous time")
    unique = df.drop_duplicates("transaction_id")
    t = pd.to_datetime(unique.trans_date, utc=True)
    require(t.dt.strftime("%Y-%m-%d").eq(unique.date).all(), "date mismatch")
    lo, hi = info["slots"]
    hist = (2*t.dt.hour + t.dt.minute//30).value_counts().reindex(range(lo, hi))
    require(hist.notna().all(), "unknown reference bin")
    return dict(rows=len(df), transactions=len(unique), dates=t.dt.date.nunique(),
                first=unique.date.min(), last=unique.date.max(), outside=int(len(t)-hist.sum()),
                counts=hist.tolist())


def check(frame, cal):
    errors = validate(frame, cal)
    require(not errors, errors)
    data = build_dataset(frame, cal)
    require(data.split.value_counts().to_dict() == {"train":3744, "validation":672, "test":672},
            "split mismatch")
    day = next_day_features(frame.iloc[:-48], cal, cal.date.iloc[-1])
    for key in ("B", "C"):
        pd.testing.assert_frame_equal(model_inputs(day, key),
                                      model_inputs(data.tail(48), key).reset_index(drop=True))


def metrics(frame, ref):
    stats = describe(frame)
    slots = frame.groupby("time_slot").passenger_count.sum().to_numpy()
    narrow = np.array([slots[a:b].sum() for a, b in P["paper_windows_slots"]])
    info = {"excluded_fraction": 1-narrow.sum()/slots.sum()}
    for i, meal in enumerate(MEALS):
        share = narrow[i]/narrow.sum()
        info[meal+"_paper_window"] = share
        info[meal+"_pp"] = 100*(share-SHARES[i])
        for group in ("weekday", "weekend"):
            key = group+"_"+meal+"_peak"
            info[key+"_delta"] = stats[key]-P[group]["centers"][i]
    lo, hi = P["zhaw"]["slots"]
    lunch = np.array([stats[f"weekday_slot{i:02}"] for i in range(lo, hi)])
    lunch /= lunch.sum()
    target = np.array(ref["counts"])/sum(ref["counts"])
    for label, curve in (("zhaw", target), ("sample", lunch)):
        info[label+"_peak"], info[label+"_width"] = peak(curve, lo)
        info.update({f"{label}_{i}":v for i, v in enumerate(curve, lo)})
    info["lunch_TV"] = abs(lunch-target).sum()/2
    return stats.to_dict(), info


def save(df, path):
    df.to_csv(path, index=False, lineterminator="\n", float_format="%.10g")


def build(out, ref):
    cal = calendar()
    require(len(cal) == P["days"] and cal.date.iloc[0] == P["start"], "calendar drift")
    out.mkdir(parents=True, exist_ok=False)
    save(cal, out/"calendar.csv")
    (out/"zhaw.json").write_text(json.dumps(ref, indent=2), encoding="utf8", newline="\n")
    log = {"python":platform.python_version(), "numpy":np.__version__, "pandas":pd.__version__,
           "protocol":"c65c6fa", "primary":"42_on.csv", "runs":[]}
    summaries, comparisons = [], []
    factors = cal.day_type.map(P["factor_percent"]).fillna(100).astype(int).to_numpy()
    for seed in SEEDS:
        base = neutral(cal, seed)
        effect = paired(base, cal)
        a, b = [x.passenger_count.to_numpy().reshape(-1, 48) for x in (base, effect)]
        require(np.array_equal(a[factors == 100], b[factors == 100]), "ordinary day changed")
        require(np.array_equal((a.sum(1)*factors+50)//100, b.sum(1)), "daily total")
        for mode, frame in (("on", effect), ("off", base)):
            check(frame, cal)
            save(frame, out/f"{seed}_{mode}.csv")
            stats, comparison = metrics(frame, ref)
            key = dict(seed=seed, mode=mode)
            summaries.append({**key, **stats})
            comparisons.append({**key, **comparison})
            log["runs"].append({**key, "rows":len(frame), "total":int(frame.passenger_count.sum()),
                                "ordinary_equal_days":int((factors==100).sum()),
                                "changed_days":int((a!=b).any(axis=1).sum()),
                                "validation_split_next_features":"passed"})
    save(pd.DataFrame(summaries), out/"statistics.csv")
    save(pd.DataFrame(comparisons), out/"comparison.csv")
    wide = pd.DataFrame(summaries).merge(pd.DataFrame(comparisons), on=["seed", "mode"])
    long = wide.melt(id_vars=["seed","mode"], var_name="metric")
    stable = long.groupby(["mode","metric"]).value.agg(["count","mean","std","min","max"])
    save(stable.reset_index(), out/"stability.csv")
    (out/"generation.json").write_text(json.dumps(log, indent=2), encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("new_folder", type=Path)
    parser.add_argument("--zhaw", type=Path)
    args = parser.parse_args()
    reference = (swiss(args.zhaw) if args.zhaw else
                 json.loads((ROOT/"frozen/zhaw.json").read_text(encoding="utf8")))
    build(args.new_folder, reference)
