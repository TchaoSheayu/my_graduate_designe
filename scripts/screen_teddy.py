"""Local diagnostics by canteen. No output of individual transactions."""
import argparse

import pandas as pd


def screen(path):
    df = pd.read_csv(path, encoding="gb18030", usecols=["Dept", "Date", "Type"])
    df = df[df.Dept.str.endswith("食堂", na=False) & df.Type.eq("消费")].copy()
    times = pd.to_datetime(df.Date, format="%Y/%m/%d %H:%M", errors="raise")
    df["day"] = times.dt.normalize()
    df["slot"] = 2 * times.dt.hour + times.dt.minute // 30
    for name, data in df.groupby("Dept"):
        # Counts describe the file only. No absent date is filled.
        daily = data.groupby(["day", "slot"]).size().unstack(fill_value=0)
        window = daily.reindex(columns=range(12, 44), fill_value=0)
        weekend = window.index.day_of_week >= 5
        totals = window.sum(axis=1)
        print(name, "all / in-window / days", len(data), totals.sum(), len(window))
        if weekend.any() and (~weekend).any():
            print("weekend ratio", totals[weekend].mean() / totals[~weekend].mean())
        for mask, label in [(~weekend, "Mon-Fri"), (weekend, "Sat-Sun")]:
            selected = window[mask]
            if selected.empty:
                continue
            print(label, len(selected), totals[mask].mean(),
                  totals[mask].quantile([.25, .5, .75]).tolist())
            for start, stop in [(12, 20), (20, 30), (30, 44)]:
                meal = selected.loc[:, start:stop-1]
                n = meal.sum().sum()
                print("meal start, rows, peak slot", start, n,
                      meal.sum().idxmax() if n else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    screen(parser.parse_args().csv)
