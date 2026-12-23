import numpy as np
import pandas as pd

from config import SIM
from src.simulator import calendar


def extreme_warnings(flow, limit=600):
    """固定业务提示线，不用测试集估算阈值，不改变原始值。"""
    counts = pd.to_numeric(flow.passenger_count, errors="coerce")
    return flow.loc[counts.gt(limit), ["datetime", "passenger_count"]].copy()


def check_history(history, target_date):
    """要求传入截至预测发起日的连续完整历史。"""
    if "date" not in history or history.date.isna().any():
        raise ValueError("历史日期缺失")
    target = pd.Timestamp(target_date)
    dates = pd.date_range(end=target - pd.Timedelta(days=1), periods=14)
    if not set(dates.strftime("%Y-%m-%d")).issubset(history.date):
        raise ValueError("预测前需要连续14天历史")
    if (history.date >= target.strftime("%Y-%m-%d")).any():
        raise ValueError("历史输入包含目标日或未来日期")


def validate(flow, cal):
    """校验模拟数据。允许截取连续整天作为演示样例。"""
    errors = []
    reference = calendar()
    for table, fields in [(cal, reference.columns),
                          (flow, ["datetime", "date", "time_slot", "time", "passenger_count", "data_source"])]:
        missing = sorted(set(fields) - set(table.columns))
        if missing or table.empty:
            return [f"空表或缺少字段 {missing}"]
        if table[fields].isna().any().any():
            errors.append("存在缺失值")
    if cal.date.duplicated().any():
        errors.append("校历日期重复")
    for label, diff in [("缺校历", set(flow.date.dropna()) - set(cal.date.dropna())),
                        ("缺客流", set(cal.date.dropna()) - set(flow.date.dropna()))]:
        if diff:
            errors.append(f"{label}日期 {min(map(str, diff))}")
    dates = reference[reference.date.isin(cal.date)]
    if (len(dates) != len(cal) or not dates.index.to_series().diff().dropna().eq(1).all()
            or not dates.reset_index(drop=True).eq(cal[reference.columns].reset_index(drop=True)).fillna(False).all().all()):
        errors.append("校历与模拟配置不符或日期不连续")
    stamp = pd.to_datetime(flow.datetime, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    if stamp.isna().any():
        errors.append("非法日期时间")
    if stamp.duplicated().any():
        errors.append("重复时间")
    expected = pd.date_range(str(dates.date.iloc[0]), periods=len(dates) * 48, freq="30min") if len(dates) else []
    gaps = pd.DatetimeIndex(expected).difference(stamp)
    if len(gaps):
        errors.append(f"缺少时段 {gaps[0]} 等共{len(gaps)}条")
    if len(stamp) != len(expected) or not stamp.is_monotonic_increasing:
        errors.append("记录数量或时间顺序错误")
    if not (flow.date.eq(stamp.dt.strftime("%Y-%m-%d")) & flow.time.eq(stamp.dt.strftime("%H:%M"))
            & flow.time_slot.eq(stamp.dt.hour * 2 + stamp.dt.minute // 30)
            & flow.data_source.eq(SIM["type"])).fillna(False).all():
        errors.append("时间字段或模拟标记不一致")
    count = pd.to_numeric(flow.passenger_count, errors="coerce")
    bad = ~np.isfinite(count) | (count < 0) | (count % 1 != 0) | count.isna()
    if bad.any():
        errors.append(f"人数必须为非负整数，首处 {flow.datetime[bad].iloc[0]}")
    start, end = SIM["hours"]
    if count[~stamp.dt.hour.between(start, end - 1)].ne(0).any():
        errors.append("停业时段客流非零")
    return errors
