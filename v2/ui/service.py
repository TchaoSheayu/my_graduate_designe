"""V2-only inputs and calculations. No Streamlit or writes to disk."""
import io
import json
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src.dashboard import TYPES, inspect_pair, tomorrow
from src.features import _compute, next_day_features
from src.model import predict_day

V2 = Path(__file__).resolve().parents[1]
DATA = V2/"formal/frozen"
EXP = V2/"experiments"
HOLD = EXP/"holdout"
BUILTIN = "正式合成数据"
TEMP = "会话临时数据"
MODES = {"rolling":"逐日滚动", "fixed":"固定模型"}
SCENARIOS = {"on":"有特殊校历影响", "off":"无特殊校历影响"}
COLUMNS = {"scheme":"模型", "mae":"全天 MAE", "open_mae":"营业 MAE", "peak_mae":"高峰 MAE",
           "bias":"高峰偏差", "breakfast":"早餐 / 分", "lunch":"午餐 / 分", "dinner":"晚餐 / 分",
           "mean_minutes":"平均 / 分"}


def verified(path):
    manifest = V2/"formal/freeze.sha256" if path.parent == DATA else EXP/"experiment.sha256"
    hashes = dict(line.split("  ")[::-1] for line in manifest.read_text().splitlines())
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != hashes[path.relative_to(V2.parent).as_posix()]:
        raise ValueError(f"V2 冻结文件校验失败：{path.name}")
    return raw


def read_csv(path):
    return pd.read_csv(io.BytesIO(verified(path)))


def pair():
    return read_csv(DATA/"42_on.csv"), read_csv(DATA/"calendar.csv")


def params():
    return json.loads(verified(EXP/"validation/selected.json"))["params"]


def example(name, flow, cal):
    f, c = flow.iloc[:20*48].copy(), cal.iloc[:20].copy()
    if name == "缺失样例":
        f = f.drop(index=23)
    if name == "异常样例":
        f.loc[23,"passenger_count"] = -5
        f.loc[24,"datetime"] = f.loc[23,"datetime"]
    return f, c


def parse(raw):
    try:
        table = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    except (ValueError, UnicodeError) as exc:
        raise ValueError("请上传非空 UTF-8 CSV，并核对分隔符和列数。") from exc
    if len(table)>5760 or not table.index.equals(pd.RangeIndex(len(table))):
        raise ValueError("请检查文件列数或日期范围，最多 120 个完整日。")
    return table


def inspect(flow, cal):
    errors, warnings = inspect_pair(flow, cal)
    if not errors:
        # Prevent unrelated uploaded columns from entering exports or session state.
        base, calendar = pair()
        if set(flow)!=set(base) or set(cal)!=set(calendar):
            errors.append("只接受与正式模板完全相同的列。")
    return errors, warnings


def historical(table, scenario="on", mode="rolling", scope="all", day=None):
    rows = table[(table.seed==42) & (table.scenario==scenario)]
    if mode is not None:
        rows = rows[rows["mode"]==mode]
    if "scope" in rows:
        rows = rows[rows.scope==scope]
    if day:
        rows = rows[rows.date==day]
    return rows.copy()


def future_input(flow, cal, kind):
    if kind not in TYPES:
        raise ValueError("未知模拟校历")
    if len(cal)<15:
        raise ValueError("次日预测至少需要连续 15 天，含 14 天历史预热。")
    target = tomorrow(flow)
    weekday = pd.Timestamp(target).day_of_week
    row = dict(date=target, weekday=weekday, is_weekend=int(weekday>=5),
               is_exam_week=int(kind=="考试日"), is_holiday=int(kind=="放假日"),
               is_event_day=int(kind=="校园活动日"), is_school_day=int(weekday<5 and kind!="放假日"))
    return next_day_features(flow, pd.concat([cal,pd.DataFrame([row])],ignore_index=True), target)


def forecast(flow, cal, kind, scheme="C", source=BUILTIN):
    if scheme not in ("B","C"):
        raise ValueError("请选择 B 或 C")
    errors,_ = inspect(flow,cal)
    if errors:
        raise ValueError("；".join(errors))
    x = future_input(flow,cal,kind)
    train = _compute(flow,cal).iloc[672:].copy()
    train["passenger_count"] = pd.to_numeric(flow.passenger_count).to_numpy()[672:]
    pred = predict_day(train,x,scheme,params())
    return pd.DataFrame({"日期":tomorrow(flow),"时间":x.datetime.str[11:16],
                         "预测人次":pred.to_numpy(),"模拟校历":kind,"模型":scheme,"来源":"模拟",
                         "历史来源":source,"训练截止":train.date.max(),"版本":"V2.0"})


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")
