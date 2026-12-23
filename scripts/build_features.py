"""只读取第一阶段文件，单独保存第二阶段结果。"""
import hashlib
import json
import pandas as pd

from config import ROOT, SIM
from src.features import build_dataset, FEATURES_B, FEATURES_C, RANGES
from src.validator import extreme_warnings


def main():
    configs = ROOT / "results/configs"
    raw = ROOT / "data/raw"
    frozen = json.loads((configs / "simulation.json").read_text(encoding="utf-8"))
    if frozen["simulation"] != SIM:
        raise ValueError("仿真配置已改变")
    for name, digest in frozen["sha256"].items():
        if hashlib.sha256((raw / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} 摘要不匹配")
    flow = pd.read_csv(raw / "passenger_flow.csv")
    data = build_dataset(flow, pd.read_csv(raw / "calendar.csv"))
    warnings = extreme_warnings(flow)
    folder = ROOT / "data/processed"
    folder.mkdir(exist_ok=True)
    data.to_csv(folder / "features.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    warnings.to_csv(folder / "extreme_warnings.csv", index=False, encoding="utf-8-sig")
    counts = data.groupby("split", sort=False).size().to_dict()
    config = {"source": "模拟", "source_sha256": frozen["sha256"], "inclusive_dates": RANGES,
              "warmup_rows_excluded": len(flow) - len(data), "samples": counts,
              "B": FEATURES_B, "C": FEATURES_C, "target": "passenger_count",
              "assessment": "逐日预测次日48段，仅使用前一日结束时可见历史"}
    (configs / "splits.json").write_text(json.dumps(config, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(counts, "warnings", len(warnings), "missing", data.isna().sum().sum())


if __name__ == "__main__":
    main()
