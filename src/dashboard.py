"""界面业务函数，不依赖 Streamlit，不写入正式数据。"""
import json
import pandas as pd

from config import ROOT
from src.meal_plan import WINDOWS
from src.features import _compute, next_day_features
from src.validator import validate, extreme_warnings
from src.model import predict_day
from src.evaluation import metrics

TYPES = ["普通日期", "考试日", "放假日", "校园活动日"]


def read_pair(name="内置数据"):
    if name == "内置数据":
        path = ROOT / "data/raw"
        file = "passenger_flow.csv"
    else:
        path = ROOT / "data/samples"
        file = {"正常样例":"normal.csv", "缺失样例":"missing.csv", "异常样例":"abnormal.csv"}[name]
    return pd.read_csv(path / file), pd.read_csv(path / "calendar.csv")


def inspect_pair(flow, cal):
    errors = validate(flow, cal)
    warnings = pd.DataFrame()
    if {"passenger_count", "datetime"} <= set(flow):
        warnings = extreme_warnings(flow)
        n = pd.to_numeric(flow.passenger_count, errors="coerce")
        bad = n.isna() | n.lt(0) | n.mod(1).ne(0)
        if bad.any():
            errors.append("非法或空白人数：" + "、".join(flow.datetime[bad].astype(str).head(5)))
    return errors, warnings


def statistics(flow, cal):
    daily = flow.groupby("date", as_index=False).passenger_count.sum().merge(cal, on="date")
    hourly = flow.groupby("time", as_index=False).passenger_count.mean()
    week = daily.groupby("weekday", as_index=False).passenger_count.mean()
    week["星期"] = week.weekday.map(lambda i: "周" + "一二三四五六日"[i])
    curves = {}
    for title, mask in [("普通教学日", cal.day_type.eq("教学日")),
                        ("周末", cal.is_weekend.eq(1)), ("考试日", cal.is_exam_week.eq(1))]:
        part = flow[flow.date.isin(cal.date[mask])]
        if not part.empty:
            curves[title] = part.groupby("time").passenger_count.mean()
    peaks = []
    for meal, (start, end) in WINDOWS.items():
        sub = hourly[hourly.time.between(f"{start:02}:00", f"{end:02}:00", inclusive="left")]
        top = sub.loc[sub.passenger_count.idxmax()]
        peaks.append((meal, top.time if top.passenger_count else "无客流高峰", top.passenger_count))
    return daily, hourly, week, pd.DataFrame(curves).rename_axis("time").reset_index(), peaks


def replay(mode, date):
    data = pd.read_csv(ROOT / "results/test" / mode / "predictions.csv")
    df = data[data.date == date].copy()
    df["time"] = df.datetime.str[11:16]
    scores = []
    for s in "ABC":
        m = metrics(df, s)
        scores.append({"方案": s, "全天 MAE": m["mae"], "高峰 MAE": m["peak_mae"],
                       "高峰偏差": m["bias"], "早餐 / 分": m["breakfast"], "午餐 / 分": m["lunch"],
                       "晚餐 / 分": m["dinner"], "平均 / 分": m["mean_minutes"]})
    return df, pd.DataFrame(scores).round(2)


def tomorrow(flow):
    return (pd.Timestamp(flow.date.max()) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def forecast(flow, cal, kind):
    errors, _ = inspect_pair(flow, cal)
    if errors:
        raise ValueError("；".join(errors))
    if len(cal) < 15:
        raise ValueError("至少需要连续15天，其中14天用于历史特征，另需至少1天作为训练样本。")
    if kind not in TYPES:
        raise ValueError("未知校历类型")
    target = tomorrow(flow)
    weekday = pd.Timestamp(target).day_of_week
    row = dict(date=target, weekday=weekday, is_weekend=int(weekday >= 5),
               is_exam_week=int(kind=="考试日"), is_holiday=int(kind=="放假日"),
               is_event_day=int(kind=="校园活动日"), is_school_day=int(weekday<5 and kind!="放假日"))
    future = pd.concat([cal, pd.DataFrame([row])], ignore_index=True)
    x = next_day_features(flow, future, target)
    # 仅使用本次历史构造训练标签；不读取测试期预测结果。
    train = _compute(flow, cal).iloc[14*48:].copy()
    train["passenger_count"] = pd.to_numeric(flow.passenger_count).to_numpy()[14*48:]
    params = json.loads((ROOT / "results/validation/selected.json").read_text(encoding="utf-8"))["params"]
    pred = predict_day(train, x, "C", params)
    return pd.DataFrame({"日期":target, "时间":x.datetime.str[11:16], "预测人次":pred.to_numpy(),
                         "模拟校历":kind, "模型":"C", "来源":"模拟"})
