"""单进程、串行、本地模拟数据。每次新建目录，不覆盖已归档记录。"""
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version
from time import perf_counter_ns

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from streamlit.testing.v1 import AppTest

from config import ROOT
from src.dashboard import read_pair, inspect_pair, forecast, TYPES
from src.features import build_dataset, model_inputs, next_day_features
from src.baseline import people
from src.meal_plan import meal_plan


def environment():
    hw = {}
    if os.name=="nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            hw["cpu"] = winreg.QueryValueEx(key,"ProcessorNameString")[0]
        mem = (ctypes.c_ulonglong*8)()
        mem[0] = ctypes.sizeof(mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            hw["ram_GiB"] = round(mem[1]/2**30,2)
    deps = [x.split("==")[0] for x in (ROOT/"requirements.txt").read_text().splitlines() if x]
    return dict(**hw, logical_cpu=os.cpu_count(), os=platform.platform(), python=sys.version,
                versions={d:version(d) for d in deps}, time=datetime.now().astimezone().isoformat(),
                base=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                code_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                             for f in [ROOT/"app.py",ROOT/"config.py",ROOT/"scripts/benchmark.py",
                                       *(ROOT/"src").glob("*.py"),*(ROOT/"ui").glob("*.py")]},
                data="120 simulated days / 5760 slots / 5088 training / 48 predictions",
                clock="perf_counter_ns",workers=1)


def main():
    folder = ROOT / "results/performance" / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    (folder/"environment.json").write_text(json.dumps(environment(),indent=2),encoding="utf-8")
    records = []

    def measure(name, fn, count=10):
        for i in range(count+1):
            error = ""
            start = perf_counter_ns()
            try:
                fn(i)
            except Exception as exc:
                error = repr(exc)
            records.append(dict(task=name, trial=i, warmup=i==0,
                                ms=(perf_counter_ns()-start)/1e6, error=error))
        pd.DataFrame(records).to_csv(folder/"raw.csv", index=False)

    flow,cal = read_pair()
    train = build_dataset(flow,cal)
    target = pd.DataFrame([dict(date="2025-12-30",weekday=1,is_weekend=0,
        is_exam_week=1,is_event_day=0,is_holiday=0,is_school_day=1)])
    day = next_day_features(flow,pd.concat([cal,target]),"2025-12-30")
    x,y = model_inputs(train,"C"),train.passenger_count
    params = json.loads((ROOT/"results/validation/selected.json").read_text())["params"]
    model = GradientBoostingRegressor(**params).fit(x,y)
    result = forecast(flow,cal,"考试日")

    def read(_):
        f,c = read_pair()
        errors,warnings = inspect_pair(f,c)
        assert not errors and len(f)==5760 and len(c)==120

    def features(_):
        assert len(build_dataset(flow,cal))==5088

    def fit(_):
        assert GradientBoostingRegressor(**params).fit(x,y).n_estimators_==params["n_estimators"]

    def predict(_):
        values = people(day,model.predict(model_inputs(day,"C")))
        assert values.tolist()==result.预测人次.tolist() and len(values)==48

    def meal(_):
        table,summary,_ = meal_plan(result,1.10)
        assert len(table)==48 and table.建议份数.sum()==summary.建议份数.sum()

    def business(_):
        plan,_,_ = meal_plan(forecast(*read_pair(),"考试日"),1.10)
        assert len(plan.to_csv(index=False).encode("utf-8-sig").splitlines())==49

    for fn in [read,features,fit,predict,meal,business]:
        measure(fn.__name__,fn)

    # 同一个 Streamlit 会话反复选校历、生成、切换页面、调整系数并核对导出内容。
    t = AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()

    def session(i):
        t.sidebar.radio[0].set_value("智能预测").run()
        t.main.radio[0].set_value("次日预测").run()
        kind = TYPES[i%len(TYPES)]
        t.main.radio[-1].set_value(kind).run()
        assert not t.metric
        t.button[0].click().run()
        assert not t.exception and len(t.metric)==3
        t.sidebar.radio[0].set_value("备餐辅助").run()
        t.slider[0].set_value([.80,1.05,1.10,1.30][i%4]).run()
        assert not t.exception and not t.error
        plan = t.dataframe[-1].value
        assert len(plan)==48 and plan.模拟校历.eq(kind).all()
        assert plan.建议份数.sum()==t.dataframe[0].value.建议份数.sum()
        assert len(plan.to_csv(index=False).splitlines())==49

    measure("session",session,30)
    frame = pd.DataFrame(records)
    stats = []
    for name,group in frame[~frame.warmup].groupby("task",sort=False):
        good = group.loc[group.error=="","ms"]
        stats.append(dict(task=name,n=len(group),failures=len(group)-len(good),
                          mean_ms=good.mean(),median_ms=good.median(),max_ms=good.max()))
    summary = pd.DataFrame(stats)
    summary.to_csv(folder/"summary.csv", index=False)
    print(folder,summary.to_string(index=False),sep="\n")
    if frame.error.ne("").any():
        raise RuntimeError("查看 raw.csv 中的失败行")


if __name__=="__main__":
    main()
