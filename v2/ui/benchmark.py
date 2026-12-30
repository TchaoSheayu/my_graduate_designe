"""V2 UI service paths, independent from formal experiments and browser timings."""
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import sklearn
import streamlit
import plotly

from src.dashboard import statistics
from src.meal_plan import meal_plan
from . import service as svc


def measure():
    f,c=svc.pair()
    pred=svc.forecast(f,c,"普通日期")
    def path():
        history,calendar=svc.pair()
        next_day=svc.forecast(history,calendar,"普通日期")
        plan,summary,_=meal_plan(next_day,1.10)
        if len(plan)!=48 or summary.建议份数.sum()!=plan.建议份数.sum():
            raise ValueError("汇总有误")
        return svc.csv_bytes(plan)
    cases={
        "load_validate":lambda: svc.inspect(*svc.pair()),
        "analysis":lambda: statistics(f,c),
        "replay":lambda: svc.historical(svc.read_csv(svc.HOLD/"predictions.csv"),day="2025-12-16"),
        "next_C":lambda: svc.forecast(f,c,"普通日期"),
        "next_B":lambda: svc.forecast(f,c,"普通日期","B"),
        "meal_export":lambda: svc.csv_bytes(meal_plan(pred,1.10)[0]),
        "workflow":path,
    }
    rows=[]
    for name,fn in cases.items():
        for trial in range(31 if name=="workflow" else 11):
            error=""
            start=time.perf_counter_ns()
            try:
                fn()
            except Exception as exc:
                error=str(exc)
            rows.append(dict(task=name,trial=trial,ms=(time.perf_counter_ns()-start)/1e6,error=error))
    return pd.DataFrame(rows)


if __name__=="__main__":
    out=Path(__file__).parent/"evidence"
    out.mkdir(exist_ok=True)
    print(platform.platform(),sys.version,platform.processor(),streamlit.__version__,
          plotly.__version__,sklearn.__version__)
    data=measure()
    data.to_csv(out/"service.csv",index=False,lineterminator="\n")
    timed=data[data.trial>0]
    summary=timed.groupby("task").ms.agg(["count","mean","median","max"])
    summary["failures"]=timed.error.ne("").groupby(timed.task).sum()
    summary.to_csv(out/"summary.csv",lineterminator="\n")
    print(summary)
    if data.error.ne("").any():
        raise RuntimeError("查看 service.csv")
