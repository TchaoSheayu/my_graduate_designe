"""Only the first 106 days of 42_on are parsed during selection."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import islice
from pathlib import Path
import io
import json
import platform

import numpy as np
import pandas as pd
import sklearn

from scripts.run_validation import GRID, ORDER, DATES, one_day
from src.evaluation import metrics, MEALS, PEAKS
from src.features import FEATURES_B, FEATURES_C, RANGES, _compute
from src.validator import validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE.parent / "formal"
FROZEN = SOURCE / "frozen"
VAL = HERE / "validation"


def digest(path):
    raw = path.read_bytes()
    if path.suffix in (".py", ".md"):
        raw = raw.replace(b"\r\n", b"\n")
    return sha256(raw).hexdigest()


def verify():
    lines = (SOURCE / "freeze.sha256").read_text().splitlines()
    if len(lines) != 25:
        raise ValueError("incomplete manifest")
    for line in lines:
        expected, name = line.split("  ")
        if digest(ROOT/name) != expected:
            raise ValueError(name)
    print("25 frozen hashes matched", flush=True)


def save(folder, name, table):
    pd.DataFrame(table).to_csv(folder/f"{name}.csv", index=False, lineterminator="\n")


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8", newline="\n")


def prefix(name, rows):
    with (FROZEN/name).open(encoding="utf-8-sig") as f:
        return pd.read_csv(io.StringIO("".join(islice(f, 1 + rows))))


def selection_data():
    flow, cal = prefix("42_on.csv", 106*48), prefix("calendar.csv", 106)
    if validate(flow, cal) or cal.date.iloc[-1] != "2025-12-15":
        raise ValueError("validation boundary")
    data = _compute(flow, cal).assign(passenger_count=flow.passenger_count).iloc[672:].copy()
    if len(data) != 4416 or data.isna().any().any():
        raise ValueError("history")
    return data


def trial(number):
    data = selection_data()
    return pd.concat([one_day(data, d, GRID[number-1]) for d in DATES],
                     ignore_index=True).assign(candidate=number, source="模拟")


def scores(frame):
    for scheme in "ABC":
        extra = {}
        for meal, (lo, hi) in MEALS.items():
            part = frame[frame.time_slot.between(lo, hi-1)]
            err = part[scheme]-part.passenger_count
            extra[meal+"_mae"] = err.abs().mean()
            extra[meal+"_bias"] = err.mean()
        yield dict(scheme=scheme, **metrics(frame, scheme), **extra)


def evaluate(frame):
    summary = [dict(scope=scope, **row) for scope, sub in
               [("all", frame), ("exam", frame[frame.is_exam_week == 1])]
               for row in scores(sub)]
    daily = [dict(date=d, **row) for d, day in frame.groupby("date") for row in scores(day)]
    return summary, daily


def main():
    verify()
    VAL.mkdir(exist_ok=False)
    dump(VAL/"protocol.json", dict(version="a2bed91", manifest=digest(SOURCE/"freeze.sha256"),
         python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
         sklearn=sklearn.__version__, source="42_on 模拟", ranges=RANGES, grid=GRID,
         order=ORDER, criterion="(B MAE + C MAE)/2, full validation", B=FEATURES_B,
         C=FEATURES_C, peak_slots=PEAKS, meals=MEALS, seeds=[42,101,202,303,404],
         scenarios=["on","off"], fixed_seeds=[42], rolling_seeds=[42,101,202,303,404]))
    with ProcessPoolExecutor(max_workers=6) as pool:
        frames = list(pool.map(trial, range(1,9)))
    rankings, summary, daily = [], [], []
    for i, frame in enumerate(frames, 1):
        rows, days = evaluate(frame)
        b, c = rows[1]["mae"], rows[2]["mae"]
        rankings.append(dict(candidate=i, **GRID[i-1], B=b, C=c, joint_mae=(b+c)/2))
        summary.extend(dict(candidate=i, **row) for row in rows)
        daily.extend(dict(candidate=i, **row) for row in days)
    rank = pd.DataFrame(rankings).sort_values(ORDER)
    best = int(rank.candidate.iloc[0])
    full = pd.concat(frames)
    save(VAL, "ranking", rank)
    save(VAL, "predictions", full)
    save(VAL, "rounds", full[["candidate","date","train_end","train_n"]].drop_duplicates())
    save(VAL, "metrics", summary)
    save(VAL, "daily", daily)
    dump(VAL/"selected.json", dict(candidate=best, params=GRID[best-1],
                                  joint_mae=float(rank.joint_mae.iloc[0])))
    print(rank[["candidate","B","C","joint_mae"]].to_string(index=False))


if __name__ == "__main__":
    main()
