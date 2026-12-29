"""只接收单地点、已核实覆盖的计数表。未知值用 NA，不用零。"""
import numpy as np
import pandas as pd

from .generator import WINDOWS


def peak(values, start):
    """最早峰顶及其连续八成高峰宽度，均以分钟表示。"""
    if not values.sum():
        return np.nan, np.nan
    top = left = right = int(values.argmax())
    cut = .8 * values[top]
    while left and values[left - 1] >= cut:
        left -= 1
    while right + 1 < len(values) and values[right + 1] >= cut:
        right += 1
    return 30 * (start + top), 30 * (right - left + 1)


def describe(frame, count="passenger_count"):
    if frame.empty:
        raise ValueError("空表")
    if "site_id" in frame and (frame.site_id.isna().any() or frame.site_id.nunique() != 1):
        raise ValueError("每次仅分析一个明确地点")
    dates = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise")
    slot = frame.time_slot
    values = pd.to_numeric(frame[count], errors="raise").astype(float)
    known = values.dropna()
    if (dates.isna().any() or not slot.isin(range(48)).all()
            or not np.isfinite(known).all() or (known < 0).any() or (known % 1 != 0).any()):
        raise ValueError("非法日期、时段或计数")
    rows = pd.DataFrame({"date": dates, "slot": slot, "n": values})
    grid = rows.pivot(index="date", columns="slot", values="n")
    grid = grid.reindex(index=pd.date_range(dates.min(), dates.max()), columns=range(48))
    full = grid.dropna()
    if full.empty:
        raise ValueError("没有完整48槽日期，不能用零补齐")
    business = full.loc[:, 12:43].sum(axis=1)
    weekend = business.index.day_of_week >= 5
    daily = business.reindex(grid.index)
    pairs = pd.concat([daily, daily.shift(7)], axis=1).dropna()
    corr = np.nan
    if len(pairs) >= 2 and pairs.nunique().min() > 1:
        corr = pairs.iloc[:, 0].corr(pairs.iloc[:, 1])
    weekday_mean = business[~weekend].mean()
    result = dict(span=len(grid), excluded=len(grid)-len(full), missing=grid.isna().sum().sum(),
                  outside=full.sum().sum()-business.sum(), mean24h=full.sum(axis=1).mean(),
                  weekend_ratio=business[weekend].mean()/weekday_mean if weekday_mean else np.nan,
                  pairs7=len(pairs), corr7=corr)
    for label, part in (("all", full), ("weekday", full[~weekend]), ("weekend", full[weekend])):
        totals = business.loc[part.index]
        prefix = label + "_"
        for name, val in dict(days=len(part), mean=totals.mean(), median=totals.median(),
                              std=totals.std(), q25=totals.quantile(.25),
                              q75=totals.quantile(.75)).items():
            result[prefix + name] = val
        curve = part.sum(axis=0).to_numpy(dtype=float)
        for i, n in enumerate(curve):
            result[f"{prefix}slot{i:02}"] = n / curve.sum() if curve.sum() else np.nan
        for meal, (lo, hi) in zip(("breakfast", "lunch", "dinner"), WINDOWS):
            section = curve[lo:hi]
            key = prefix + meal
            result[key + "_share"] = section.sum()/totals.sum() if totals.sum() else np.nan
            result[key + "_peak"], result[key + "_width"] = peak(section, lo)
    return pd.Series(result, dtype=float)


def audit_split(frame, cutoff, count="passenger_count"):
    """按预先指定的分界日检查样本支持度，不拟合或自动挑选分界。"""
    describe(frame, count)  # 全表先检查跨分区地点一致性与重复
    before = pd.to_datetime(frame.date) < pd.Timestamp(cutoff)
    rows = {}
    for label, part in (("calibration", frame[before]), ("holdout", frame[~before])):
        summary = describe(part, count)
        rows[label] = summary[["all_days", "weekday_days", "weekend_days", "pairs7"]]
    return pd.DataFrame(rows).T


def compare(reference, sample, reference_count="passenger_count"):
    a = describe(reference, reference_count)
    b = describe(sample)
    table = pd.DataFrame({"reference": a, "sample": b, "delta": b-a})
    for group in ("all", "weekday", "weekend"):
        diff = table.loc[table.index.str.startswith(group + "_slot"), "delta"]
        table.loc[group + "_TV", "delta"] = .5 * diff.abs().sum(min_count=48)
    return table
