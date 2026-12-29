"""只读候选 CSV，控制台输出聚合诊断。不要提交个人小票的逐日统计。"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd


def profile(times):
    dates = times.dt.normalize()
    days = dates.value_counts().sort_index()
    if days.empty:
        raise ValueError("无可解析的日期")
    span = pd.date_range(days.index.min(), days.index.max())
    print("有效记录、活跃日、跨度、无记录日", len(times.dropna()), len(days),
          len(span), len(span) - len(days))
    print("首尾、活跃日最小/均值/最大", span[0], span[-1], days.min(), days.mean(), days.max())
    observed = days.reindex(span).notna()
    print("连续有记录最长天数", int(observed.groupby((~observed).cumsum()).sum().max()))
    for weekend in (False, True):
        group = days[(days.index.day_of_week >= 5) == weekend]
        print("周末" if weekend else "周一至五", len(group), group.sum(), group.mean())
    slots = times.dt.hour * 2 + times.dt.minute // 30
    counts = slots.value_counts().reindex(range(48), fill_value=0)
    print("00:00 起每半小时累计", counts.tolist())
    for start, end in [(6, 10), (10, 15), (15, 22)]:
        window = counts.iloc[start * 2:end * 2]
        peak = int(window.idxmax())
        print(start, f"{peak//2:02}:{peak%2*30:02}" if window.max() else "无记录", window.max())
    print("窗口外", counts.iloc[:12].sum() + counts.iloc[44:].sum())
    return days


def inspect(kind, path):
    with path.open("rb") as stream:
        print("SHA256", hashlib.file_digest(stream, "sha256").hexdigest())
    opts = {"zhaw": {"sep": ";"}, "card": {"encoding": "gb18030"}, "receipt": {}}
    df = pd.read_csv(path, low_memory=False, **opts[kind])
    print("行列、完全重复", df.shape, df.duplicated().sum())
    if kind == "zhaw":
        keys = ["transaction_id", "trans_date", "shop_description"]
        # 保留文件中的钟面值。Z 是否真实表示 UTC 还需要采集方确认。
        t = pd.to_datetime(df.trans_date, utc=True, errors="coerce").dt.tz_localize(None)
        print("日期冲突", (t.dt.strftime("%Y-%m-%d") != df.date).sum())
        print("交易号、不同交易号时间门店组合", df.transaction_id.nunique(),
              len(df.drop_duplicates(keys)))
        keep = ~df.duplicated(keys)
    elif kind == "card":
        keys = ["Type", "Date", "Dept"]
        t = pd.to_datetime(df.Date, format="%Y/%m/%d %H:%M", errors="coerce")
        keep = df.Type.eq("消费") & df.Dept.str.endswith("食堂", na=False)
        print("去序号重复、食堂非正金额", df.drop(columns="Index").duplicated().sum(),
              (df.loc[keep, "Money"] <= 0).sum())
    else:
        keys = ["receipt_id", "purchase_datetime", "venue_type", "is_refund"]
        t = pd.to_datetime(df.purchase_datetime, errors="coerce")
        keep = df.is_refund.eq(0) & df.venue_type.eq("столовая")
    print("关键空值、非法时间", df[keys].isna().sum().sum(), t.isna().sum())
    for label, series in [("全表", t), ("筛选", t[keep])]:
        print(label)
        days = profile(series)
        if kind != "receipt":
            span = pd.date_range(days.index.min(), days.index.max())
            print("无记录日期", span.difference(days.index).strftime("%Y-%m-%d").tolist())
            print("有记录日期及数量", days.rename_axis("date").to_csv(header=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["zhaw", "card", "receipt"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    inspect(args.kind, args.path)
