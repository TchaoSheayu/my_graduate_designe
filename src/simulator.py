import numpy as np
import pandas as pd

from config import SIM


def calendar():
    dates = pd.date_range(SIM["start"], periods=SIM["days"])
    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "weekday": dates.day_of_week.astype("int64")})
    df["is_weekend"] = (df.weekday >= 5).astype(int)
    df["is_holiday"] = df.date.between(*SIM["holiday"]).astype(int)
    df["is_exam_week"] = 0
    for start, end in SIM["exam"]:
        df.loc[df.date.between(start, end), "is_exam_week"] = 1
    df["is_event_day"] = df.date.isin(SIM["event"]).astype(int)
    df["is_school_day"] = ((df.weekday < 5) & (df.is_holiday == 0)).astype(int)
    df["semester_week"] = df.index // 7 + 1
    df["day_type"] = np.select(
        [df.is_holiday == 1, df.is_event_day == 1, df.is_exam_week == 1, df.is_weekend == 1],
        ["放假", "活动", "考试", "周末"], default="教学日")
    df["remark"] = "模拟" + df.day_type
    df["data_source"] = SIM["type"]
    return df


def generate_flow(cal):
    rng = np.random.default_rng(SIM["seed"])
    minutes = np.arange(48) * 30
    opening, closing = SIM["hours"]
    rows = []
    for day in cal.itertuples():
        # 先移动考试日峰顶，再给每餐加入独立的小幅随机偏移。
        centers = np.array(SIM["centers"]) + day.is_exam_week * np.array(SIM["exam_shift"])
        centers = centers + rng.uniform(-SIM["jitter"], SIM["jitter"], 3)
        curve = np.full(48, SIM["base"], dtype=float)
        for center, height, width in zip(centers, SIM["height"], SIM["width"]):
            curve += height * np.exp(-0.5 * ((minutes - center) / width) ** 2)

        daily = np.clip(rng.normal(1, SIM["daily_std"]), .8, 1.2)
        expected = curve * SIM["weekday"][day.weekday] * SIM["special"].get(day.day_type, 1) * daily
        noisy = rng.normal(expected, np.maximum(2, expected * SIM["noise"]))
        counts = np.maximum(0, np.rint(noisy)).astype(int)
        counts[(minutes < opening * 60) | (minutes >= closing * 60)] = 0
        for slot, count in enumerate(counts):
            time = f"{slot // 2:02d}:{slot % 2 * 30:02d}"
            rows.append((f"{day.date} {time}:00", day.date, slot, time, count, SIM["type"]))
    return pd.DataFrame(rows, columns=["datetime", "date", "time_slot", "time",
                                       "passenger_count", "data_source"])
