"""与本地 Python 计时分开，记录真实 Edge 交互至图表就绪。"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from urllib.request import urlopen

import pandas as pd
from playwright.sync_api import sync_playwright, expect
from config import ROOT

folder = ROOT / "results/performance" / datetime.now().strftime("edge-%Y%m%d-%H%M%S")
folder.mkdir(parents=True)
url = "http://127.0.0.1:8527"
env = os.environ.copy()
env.pop("PYTHONPATH",None)
server = subprocess.Popen([os.environ.get("GD_PYTHON",sys.executable),"-m","streamlit","run",
                           "app.py","--server.port=8527","--server.address=127.0.0.1",
                           "--server.headless=true"],env=env)
records = []
try:
    for _ in range(100):
        try:
            if urlopen(url+"/_stcore/health",timeout=1).status==200:
                break
        except OSError:
            time.sleep(.2)
    if server.poll() is not None:
        raise RuntimeError("启动失败")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge",headless=True)
        p = browser.new_page(viewport={"width":1500,"height":1100})
        p.set_default_timeout(30000)
        p.goto(url)
        p.get_by_text("智能预测",exact=True).click()
        p.get_by_text("次日预测",exact=True).click()
        meta = dict(edge=browser.version, commit=subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip(), timestamp=datetime.now().astimezone().isoformat())
        (folder/"environment.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
        for i in range(11):
            kind = ["考试日","普通日期"][i%2]
            p.get_by_text(kind,exact=True).click()
            expect(p.get_by_text("预计全天客流",exact=True)).to_have_count(0)
            button = p.get_by_text("生成次日预测",exact=True)
            button.wait_for()
            error = ""
            start = time.perf_counter_ns()
            try:
                button.click()
                p.get_by_text("预计全天客流",exact=True).wait_for()
                p.locator(".js-plotly-plot .subplot").first.wait_for()
                p.get_by_text("下载预测 CSV",exact=True).wait_for()
                p.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))")
            except Exception as exc:
                error = str(exc)
            records.append(dict(trial=i,kind=kind,ms=(time.perf_counter_ns()-start)/1e6,error=error))
        browser.close()
finally:
    server.terminate()
    server.wait(timeout=15)
    pd.DataFrame(records).to_csv(folder/"raw.csv",index=False,encoding="utf-8-sig")
df = pd.DataFrame(records[1:])
ms = df.loc[df.error=="","ms"]
summary = pd.DataFrame([dict(task="edge",n=len(df),failures=len(df)-len(ms),
                             mean_ms=ms.mean(),median_ms=ms.median(),max_ms=ms.max())])
summary.to_csv(folder/"summary.csv",index=False)
print(folder,summary)
assert len(ms)==10
