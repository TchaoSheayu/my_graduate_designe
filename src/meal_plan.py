"""半小时预测转备餐计划。动态高峰不参与模型评价。"""
from decimal import Decimal, InvalidOperation
from typing import cast

import pandas as pd

from config import SIM

WINDOWS = cast(dict[str, list[int]], SIM["windows"])


def clock(slot):
    return f"{slot//2:02d}:{slot%2*30:02d}"


def peak_interval(counts, start, end):
    """返回 [起点, 终点) 编号。只扩展最早峰顶所在的连续段。"""
    top = max(range(start, end), key=counts.__getitem__)
    if counts[top] == 0:
        return None
    left, right = top, top + 1
    # 5倍客流 >= 4倍峰值，包含刚好80%的时段。
    while left > start and 5 * counts[left-1] >= 4 * counts[top]:
        left -= 1
    while right < end and 5 * counts[right] >= 4 * counts[top]:
        right += 1
    return left, right


def meal_plan(result, factor=1.00):
    try:
        value = Decimal(str(factor))
    except InvalidOperation as exc:
        raise ValueError("份量系数无效") from exc
    if not value.is_finite() or not Decimal("0.80") <= value <= Decimal("1.30") or value % Decimal("0.05"):
        raise ValueError("份量系数须为0.80至1.30，步长0.05")
    percent = int(value * 100)
    required = ["日期", "时间", "预测人次", "模拟校历", "来源"]
    if (not isinstance(result, pd.DataFrame) or len(result) != 48 or not result.columns.is_unique
            or not set(required).issubset(result) or result[required].isna().any().any()
            or result.时间.tolist() != [clock(i) for i in range(48)]
            or result.日期.nunique() != 1 or result.模拟校历.nunique() != 1
            or not result.来源.eq("模拟").all()
            or pd.isna(pd.to_datetime(result.日期.iloc[0], format="%Y-%m-%d", errors="coerce"))):
        raise ValueError("预测结果须包含同一模拟日期、同一校历的48个有序半小时时段")
    numbers = pd.to_numeric(result.预测人次, errors="coerce")
    if not ((numbers >= 0) & (numbers % 1 == 0)).all():
        raise ValueError("预测人次必须是非负整数")
    counts = [int(n) for n in numbers]
    rows, summary, intervals = [], [], {}
    meals = ["停业"] * 48
    flags = ["否"] * 48
    for name, (a,b) in WINDOWS.items():
        start, end = a*2, b*2
        meals[start:end] = [name] * (end-start)
        span = peak_interval(counts, start, end)
        if span:
            left, right = span
            flags[left:right] = ["是"] * (right-left)
            intervals[name] = span
    for i, n in enumerate(counts):
        portions = 0 if meals[i]=="停业" else (n * percent + 99) // 100
        rows.append([result.日期.iloc[0], clock(i), clock(i+1), meals[i], n, f"{value:.2f}",
                     portions, flags[i], result.模拟校历.iloc[0], "模拟"])
    plan = pd.DataFrame(rows, columns=["日期","时间","结束时间","餐次","预测人次","份量系数",
                                      "建议份数","高峰标记","模拟校历","来源"])
    # 保留原预测供复核，异常停业记录不得计入建议份数。
    plan.attrs["closed_nonzero"] = plan.loc[
        plan.餐次.eq("停业") & plan.预测人次.ne(0), "时间"
    ].tolist()
    for name in WINDOWS:
        part = plan[plan.餐次 == name]
        span = intervals.get(name)
        label = f"{clock(span[0])}–{clock(span[1])}" if span else "无客流高峰"
        summary.append([name, part.预测人次.sum(), label, part.建议份数.sum()])
    return plan, pd.DataFrame(summary, columns=["餐次","预测人次","高峰区间","建议份数"]), intervals
