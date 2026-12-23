"""仅验证，不接触12月16日及以后的样本。"""
import io
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice, product

import pandas as pd
import sklearn

from config import ROOT
from src.baseline import baseline
from src.evaluation import align, metrics
from src.features import FEATURES_B, FEATURES_C
from src.model import predict_day

OUT = ROOT / "results/validation"
DATES = pd.date_range("2025-12-02", "2025-12-15").strftime("%Y-%m-%d")
GRID = [dict(n_estimators=n, learning_rate=rate, max_depth=depth, min_samples_leaf=5,
             random_state=42, loss="squared_error")
        for n, rate, depth in product([100, 200], [.05, .1], [3, 4])]
ORDER = ["joint_mae", "max_depth", "n_estimators", "learning_rate"]


def load_data():
    # 只解析表头和78+14天的记录，不加载独立测试行。
    with (ROOT / "data/processed/features.csv").open(encoding="utf-8-sig") as f:
        data = pd.read_csv(io.StringIO("".join(islice(f, 1 + 92 * 48))))
    stamps = pd.date_range("2025-09-15", periods=92*48, freq="30min")
    if (not data.datetime.tolist() == stamps.strftime("%Y-%m-%d %H:%M:%S").tolist()
            or data.date.tolist() != stamps.strftime("%Y-%m-%d").tolist()
            or data.split.tolist() != ["train"] * 3744 + ["validation"] * 672
            or data.isna().any().any()):
        raise ValueError("训练或验证范围不符")
    return data


def one_day(data, target, params):
    if target not in DATES:
        raise ValueError("超出验证期")
    train = data[data.date < target]
    day = data[data.date == target]
    if len(train) != (pd.Timestamp(target) - pd.Timestamp("2025-09-15")).days * 48:
        raise ValueError("训练记录数错误")
    inputs = day[["date", "datetime", *FEATURES_C]]
    preds = {"A": baseline(inputs)}
    for scheme in ("B", "C"):
        preds[scheme] = predict_day(train, inputs, scheme, params)
    return align(day, preds).assign(train_end=train.date.max(), train_n=len(train))


def run_candidate(item):
    number, params = item
    data = load_data()
    frame = pd.concat([one_day(data, date, params) for date in DATES], ignore_index=True)
    rows = []
    for scope, subset in [("all", frame), ("exam", frame[frame.is_exam_week == 1])]:
        for scheme in "ABC":
            rows.append(dict(candidate=number, scope=scope, scheme=scheme, **metrics(subset, scheme)))
    score = (rows[1]["mae"] + rows[2]["mae"]) / 2
    summary = dict(candidate=number, **params, B=rows[1]["mae"], C=rows[2]["mae"], joint_mae=score)
    return frame.assign(candidate=number, data_source="模拟"), rows, summary


def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    save_json("protocol.json", dict(source="模拟", sklearn=sklearn.__version__, grid=GRID,
        B=FEATURES_B, C=FEATURES_C, dates=DATES.tolist(), train_start="2025-09-15",
        rank_ascending=ORDER, joint_mae="(B全天MAE+C全天MAE)/2", rounding="非负四舍五入，停业归零"))
    with ProcessPoolExecutor(max_workers=4) as pool:
        trials = list(pool.map(run_candidate, enumerate(GRID, 1)))
    frames, records, summaries = zip(*trials)
    ranking = pd.DataFrame(summaries).sort_values(ORDER)
    best = int(ranking.candidate.iloc[0])
    full = pd.concat(frames, ignore_index=True)
    scores = pd.DataFrame([row for trial in records for row in trial])
    daily = [dict(candidate=i, date=d, scheme=s, **metrics(group, s))
             for (i, d), group in full.groupby(["candidate", "date"]) for s in "ABC"]
    rounds = full[["candidate", "train_end", "train_n", "date"]].drop_duplicates()
    for name, table in [("predictions", full), ("ranking", ranking), ("metrics", scores),
                        ("rounds", rounds), ("daily", pd.DataFrame(daily))]:
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    save_json("selected.json", dict(candidate=best, params=GRID[best-1],
                                   joint_mae=float(ranking.joint_mae.iloc[0])))
    print(ranking.to_string(index=False))
    print(scores[scores.candidate == best].to_string(index=False))


if __name__ == "__main__":
    main()
