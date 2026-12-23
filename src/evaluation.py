"""V1.1 固定评价窗口，单位为半小时编号，右端点不计入。"""
import numpy as np
import pandas as pd

MEALS = {"breakfast": (12, 20), "lunch": (20, 30), "dinner": (30, 44)}
PEAKS = [(14, 18), (22, 26), (34, 38)]


def align(day, predictions):
    frame = day.set_index("datetime")[["date", "time_slot", "is_exam_week", "passenger_count"]].copy()
    expected = pd.date_range(day.date.iloc[0], periods=48, freq="30min").strftime("%Y-%m-%d %H:%M:%S")
    if not frame.index.equals(expected) or not np.array_equal(frame.time_slot, np.arange(48)):
        raise ValueError("实际时间不完整")
    for name, series in predictions.items():
        if not series.index.is_unique or set(series.index) != set(frame.index):
            raise ValueError("预测时间不匹配")
        frame[name] = series
    if frame.isna().any().any():
        raise ValueError("评价样本有缺失")
    return frame.reset_index()


def metrics(frame, name):
    ordered = frame.sort_values("datetime")
    if (ordered.empty or ordered.datetime.duplicated().any() or
            not ordered.groupby("date").size().eq(48).all()):
        raise ValueError("需要完整且唯一的逐日记录")
    y = ordered.passenger_count.to_numpy().reshape(-1, 48)
    p = ordered[name].to_numpy().reshape(-1, 48)
    delta = p - y
    high = np.concatenate([delta[:, a:b] for a, b in PEAKS], axis=1)
    result = dict(n=delta.size, mae=abs(delta).mean(), open_mae=abs(delta[:, 12:44]).mean(),
                  peak_mae=abs(high).mean(), bias=high.mean())
    times = []
    for meal, (a, b) in MEALS.items():
        # argmax 遇并列取最早，整餐全零也取窗口起点。
        times.append(abs(p[:, a:b].argmax(1) - y[:, a:b].argmax(1)) * 30)
        result[meal] = times[-1].mean()
        for key, values in [("actual", y), ("pred", p)]:
            result[f"{meal}_{key}_zero"] = int((values[:, a:b].max(1) == 0).sum())
    result["mean_minutes"] = np.mean(times)
    return result
