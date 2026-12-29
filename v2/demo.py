"""python -m v2.demo 仅写独立样例统计，不写逐行合成数据。"""
from pathlib import Path

import numpy as np
import pandas as pd

from .generator import Settings, calendar, generate_flow
from .similarity import compare

SEEDS = (42, 101, 202, 303, 404)


def fixture():
    # 独立手工三角形曲线，用于检查工具，不是观测数据。
    dates = pd.date_range("2024-01-01", periods=28)
    slot = np.arange(48)
    shape = sum(np.maximum(0, height - 40 * abs(slot-center))
                for center, height in [(15, 120), (24, 200), (36, 160)])
    return pd.DataFrame({"date": np.repeat(dates.strftime("%Y-%m-%d"), 48),
                         "time_slot": np.tile(slot, 28),
                         "example_count": np.concatenate([
                             shape * (3 if d.day_of_week >= 5 else 4) // 4 for d in dates])})


def run():
    reference = fixture()
    results = {}
    for seed in SEEDS:
        sample = generate_flow(calendar(), Settings(seed=seed))
        results[seed] = compare(reference, sample, "example_count")
    return pd.concat(results, names=["seed", "metric"])


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "checks"
    folder.mkdir(exist_ok=True)
    table = run()
    table.to_csv(folder / "example_comparison.csv", float_format="%.8g", lineterminator="\n")
    # TV 是两个分布间的距离，其余行统计样例本身。
    values = table["sample"].copy()
    tv = values.index.get_level_values("metric").str.endswith("_TV")
    values.loc[tv] = table.loc[tv, "delta"]
    report = values.groupby("metric").agg(["count", "mean", "std", "min", "max"])
    report.to_csv(folder / "example_stability.csv", float_format="%.8g", lineterminator="\n")
    print(report.loc[["all_mean", "weekend_ratio", "corr7", "all_TV"]])
