import pandas as pd

from config import SIM


def summarize(flow, cal):
    groups = {"工作日": cal.weekday < 5, "周末": cal.weekday >= 5,
              "普通教学日": cal.day_type == "教学日", "考试周": cal.is_exam_week == 1}
    rows, peaks = [], []
    for name, mask in groups.items():
        part = flow[flow.date.isin(cal.date[mask])]
        totals = part.groupby("date").passenger_count.sum()
        row = dict(来源="模拟", 分组=name, 天数=len(totals), 总人次=totals.sum(),
                   日均人次=totals.mean(), 每段均值=part.passenger_count.mean())
        for meal, (start, end) in SIM["windows"].items():
            subset = part[part.time_slot.between(start * 2, end * 2 - 1)]
            # 并列选最早峰值。分钟均值能保留跨日的亚半小时差异。
            daily = subset.loc[subset.groupby("date").passenger_count.idxmax()]
            row[meal + "平均分钟"] = daily.time_slot.mean() * 30
            row[meal + "均线峰"] = subset.groupby("time").passenger_count.mean().idxmax()
            peaks.append(daily.assign(group=name, meal=meal))
        rows.append(row)
    return pd.DataFrame(rows).round(2), pd.concat(peaks, ignore_index=True)
