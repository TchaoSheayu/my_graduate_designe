"""独立测试。只读第三阶段冻结参数，不搜索参数。"""
import hashlib
import json
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

from config import ROOT
from src.features import FEATURES_B, FEATURES_C, model_inputs, next_day_features
from src.model import predict_day
from src.baseline import baseline, people
from src.evaluation import align, metrics

OUT = ROOT / "results/test"
DATES = pd.date_range("2025-12-16", "2025-12-29").strftime("%Y-%m-%d")
FILES = ["data/raw/calendar.csv", "data/raw/passenger_flow.csv",
         "data/processed/features.csv", "results/validation/selected.json"]


def save(folder, name, frame):
    frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")


def experiment(data, days, params, mode):
    initial = data[data.date < DATES[0]]
    if len(initial) != 4416 or mode not in ("fixed", "rolling"):
        raise ValueError("初始样本或实验模式错误")
    models = {}
    if mode == "fixed":
        for s in "BC":
            models[s] = GradientBoostingRegressor(**params).fit(
                model_inputs(initial, s), initial.passenger_count)
    frames = []
    for i, target in enumerate(DATES):
        train = initial if models else data[data.date < target]
        if train.date.max() >= target or len(train) != 4416 + (0 if models else i * 48):
            raise ValueError("训练窗口错误")
        x = days[target]
        preds = {"A": baseline(x)}
        for s in "BC":
            if models:
                preds[s] = people(x, models[s].predict(model_inputs(x, s)))
            else:
                preds[s] = predict_day(train, x, s, params)
        actual = data[data.date == target]
        frames.append(align(actual, preds).assign(train_end=train.date.max(), train_n=len(train),
                      history_end=data.loc[data.date < target, "date"].max(), mode=mode, source="模拟"))
    return pd.concat(frames, ignore_index=True)


def main():
    paths = [ROOT / f for f in FILES]
    flow, cal = pd.read_csv(paths[1]), pd.read_csv(paths[0])
    data = pd.read_csv(paths[2])
    frozen = json.loads(paths[3].read_text(encoding="utf-8"))
    hashes = {f: hashlib.sha256(path.read_bytes()).hexdigest() for f, path in zip(FILES, paths)}
    if data.datetime.tolist() != flow.datetime.iloc[672:].tolist() or len(data) != 5088:
        raise ValueError("时间键不一致")
    pd.testing.assert_series_equal(data.passenger_count, flow.passenger_count.iloc[672:].reset_index(drop=True))
    days = {}
    for target in DATES:
        # 仅使用昨天结束时可见的客流，一次生成48行，不传当天标签。
        x = next_day_features(flow[flow.date < target], cal[cal.date <= target], target)
        pd.testing.assert_frame_equal(x, data.loc[data.date == target, x.columns].reset_index(drop=True))
        days[target] = x
    for mode in ("rolling", "fixed"):
        folder = OUT / mode
        folder.mkdir(parents=True, exist_ok=True)
        config = dict(mode=mode, source="模拟", frozen=frozen, sha256=hashes,
                      sklearn=sklearn.__version__, B=FEATURES_B, C=FEATURES_C,
                      dates=DATES.tolist(), initial_end="2025-12-15", fits_per_model=14 if mode=="rolling" else 1)
        (folder / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        frame = experiment(data, days, frozen["params"], mode)
        save(folder, "predictions", frame)
        save(folder, "rounds", frame[["date", "train_end", "train_n", "history_end"]].drop_duplicates())
        scores = pd.DataFrame([dict(scope=k, scheme=s, **metrics(f, s))
            for k, f in [("all", frame), ("exam", frame[frame.is_exam_week == 1])] for s in "ABC"])
        save(folder, "metrics", scores)
        daily = pd.DataFrame([dict(date=d, scheme=s, **metrics(g, s))
                              for d, g in frame.groupby("date") for s in "ABC"])
        save(folder, "daily", daily)
        print(mode, scores.iloc[:, [0,1,2,3,4,5,6,7,10,13,16]].round(3).to_string(index=False))
        print(daily.pivot(index="date", columns="scheme", values="mae").round(2))


if __name__ == "__main__":
    main()
