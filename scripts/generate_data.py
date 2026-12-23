import hashlib
import json
import pandas as pd

from config import ROOT, SIM
from src.simulator import calendar, generate_flow
from src.validator import validate
from src.analysis import summarize


def save(df, path):
    target = ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False, encoding="utf-8-sig", lineterminator="\n")


def main():
    cal = calendar()
    flow = generate_flow(cal)
    if errors := validate(flow, cal):
        raise ValueError(errors)
    save(cal, "data/raw/calendar.csv")
    save(flow, "data/raw/passenger_flow.csv")
    normal = flow.head(48).copy()
    save(cal.head(1), "data/samples/calendar.csv")
    save(normal, "data/samples/normal.csv")
    missing = normal.drop(23).astype({"passenger_count": "Int64"})
    missing.loc[14, "passenger_count"] = pd.NA
    save(missing, "data/samples/missing.csv")
    abnormal = normal.astype({"passenger_count": object})
    abnormal.loc[14, "passenger_count"] = -5
    abnormal.loc[24, "passenger_count"] = "abc"
    abnormal.loc[35, "datetime"] = "2025-02-30 17:30:00"
    abnormal.loc[36] = abnormal.loc[37]
    save(abnormal, "data/samples/abnormal.csv")

    summary, peaks = summarize(flow, cal)
    save(summary, "results/statistics/summary.csv")
    save(peaks, "results/statistics/daily_peaks.csv")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((ROOT / "data/raw").glob("*.csv"))}
    path = ROOT / "results/configs/simulation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"simulation": SIM, "sha256": hashes}, ensure_ascii=False,
                               indent=2), encoding="utf-8")
    print(len(flow), len(cal))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
