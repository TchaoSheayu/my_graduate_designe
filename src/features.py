"""逐日预测特征。日期和时间仅用于对齐，模型输入必须使用白名单。"""
import pandas as pd

from src.validator import check_history, validate

LAGS = (1, 7, 14)
WINDOWS = (3, 7, 14)
SPECIAL = ["is_exam_week", "is_holiday", "is_event_day", "is_school_day"]
FEATURES_B = ["time_slot", "weekday", "is_weekend",
              *[f"lag_{n}d" for n in LAGS], *[f"rolling_mean_{n}d" for n in WINDOWS]]
FEATURES_C = FEATURES_B + SPECIAL
RANGES = {
    "warmup": ("2025-09-01", "2025-09-14"),
    "train": ("2025-09-15", "2025-12-01"),
    "validation": ("2025-12-02", "2025-12-15"),
    "test": ("2025-12-16", "2025-12-29"),
}


def model_inputs(frame, scheme):
    columns = {"B": FEATURES_B, "C": FEATURES_C}[scheme]
    return frame.loc[:, columns].copy()


def _compute(rows, cal):
    # 已校验每天48条且无断档。同一列时段分组内，一行就是一天。
    out = rows[["datetime", "date", "time_slot"]].merge(
        cal[["date", "weekday", "is_weekend", *SPECIAL]],
        on="date", validate="many_to_one", how="left")
    counts = pd.to_numeric(rows.passenger_count).reset_index(drop=True)
    by_slot = counts.groupby(out.time_slot)
    for n in LAGS:
        out[f"lag_{n}d"] = by_slot.shift(n)
    # 从昨天开始向前取，不把目标日纳入窗口。
    prior = out.lag_1d.groupby(out.time_slot)
    for n in WINDOWS:
        out[f"rolling_mean_{n}d"] = prior.transform(lambda s: s.rolling(n).mean())
    return out[["datetime", "date", *FEATURES_C]]


def build_dataset(flow, cal):
    if errors := validate(flow, cal):
        raise ValueError(errors)
    result = _compute(flow, cal)
    result["passenger_count"] = pd.to_numeric(flow.passenger_count).to_numpy()
    result["split"] = ""
    for name, (start, end) in RANGES.items():
        mask = result.date.between(start, end)
        if mask.sum() != len(pd.date_range(start, end)) * 48:
            raise ValueError(f"{name} 日期不完整")
        result.loc[mask, "split"] = name
    result = result.loc[result.split != "warmup"].reset_index(drop=True)
    if result.isna().any().any() or result.split.eq("").any():
        raise ValueError("特征或时间划分不完整")
    result["data_source"] = "模拟"
    return result


def next_day_features(history, cal, target_date):
    """history 仅传截至昨天的客流，cal 含历史和目标日已知校历。"""
    target = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    check_history(history, target)
    past_cal = cal.loc[cal.date.isin(history.date)]
    if errors := validate(history, past_cal):
        raise ValueError(errors)
    day = cal.loc[cal.date == target]
    required = ["weekday", "is_weekend", *SPECIAL]
    if (len(day) != 1 or day[required].isna().any().any()
            or not day[SPECIAL].isin([0, 1]).all().all()):
        raise ValueError("目标日校历缺失、重复或标记非法")
    weekday = pd.Timestamp(target).day_of_week
    if day.weekday.iloc[0] != weekday or day.is_weekend.iloc[0] != int(weekday >= 5):
        raise ValueError("目标日星期信息错误")
    # 目标行只填时间，不传实际人数。只保留最长窗口所需的历史。
    times = pd.date_range(target, periods=48, freq="30min")
    future = pd.DataFrame({"date": target, "datetime": times.strftime("%Y-%m-%d %H:%M:%S"),
                           "time_slot": range(48)})
    rows = pd.concat([history.tail(14 * 48), future], ignore_index=True)
    out = _compute(rows, pd.concat([past_cal, day])).tail(48).reset_index(drop=True)
    if out.isna().any().any():
        raise ValueError("次日特征不完整")
    return out
