"""方案A和三种方案共用的人数输出规则。"""
import numpy as np
import pandas as pd


def people(day, values):
    slots = day.time_slot.to_numpy()
    values = np.asarray(values, dtype=float)
    if (not np.array_equal(slots, np.arange(48)) or values.shape != (48,)
            or not np.isfinite(values).all() or day.date.nunique() != 1):
        raise ValueError("需要同一天按时段排列的48个有限值")
    counts = np.floor(np.maximum(values, 0) + 0.5).astype(int)
    counts[(slots < 12) | (slots >= 44)] = 0
    return pd.Series(counts, index=day.datetime.to_numpy())


def baseline(day):
    return people(day, day.lag_7d)
