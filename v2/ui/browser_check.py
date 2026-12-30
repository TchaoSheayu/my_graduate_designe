"""Optional QA only. Run from repository root with Playwright on PYTHONPATH."""
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from playwright.sync_api import sync_playwright, expect

from v2.ui.service import pair, example, csv_bytes

OUT=Path(__file__).parent/"evidence"
URL="http://127.0.0.1:8576"
timings=[]


def exercise(browser,width,height):
    p=browser.new_page(viewport=dict(width=width,height=height),locale="zh-CN")
    p.set_default_timeout(12000)
    def label(s):
        return p.get_by_text(s,exact=True).first
    def click(s):
        label(s).click()
    def see(s):
        p.get_by_text(s,exact=False).first.wait_for()
    def shot(name,plots=0):
        expect(p.locator(".js-plotly-plot")).to_have_count(plots)
        p.wait_for_timeout(550)
        assert not p.locator('[data-testid="stException"]').count()
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert p.locator(".js-plotly-plot").evaluate_all(
            "els => els.every(e=>e.getBoundingClientRect().right <= innerWidth+1)")
        p.screenshot(path=OUT/f"{width}-{name}.png")
        print(width,name,flush=True)
    def download(s):
        with p.expect_download() as dl:
            click(s)
        return pd.read_csv(dl.value.path(),encoding="utf-8-sig")
    def generate():
        start=time.perf_counter_ns()
        click("生成次日预测")
        see("预计全天客流")
        see("下载预测 CSV")
        p.locator(".js-plotly-plot .subplot").first.wait_for()
        p.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))")
        return (time.perf_counter_ns()-start)/1e6

    p.goto(URL)
    for s in ["262,981","2,191.51","13.1622","5,760"]:
        see(s)
    shot("home",2)
    click("数据管理")
    see("质量检查通过")
    shot("data")
    assert len(download("下载客流明细"))==5760
    click("模拟校历")
    assert len(download("下载模拟校历"))==120
    if width==1440:
        for s in ["正常样例","缺失样例","异常样例"]:
            click(s)
            see("载入本次会话" if s=="正常样例" else "缺少时段" if s=="缺失样例" else "非法或空白人数")
        click("上传 CSV")
        inputs=p.locator('input[type=file]')
        expect(inputs).to_have_count(2)
        f,c=pair()
        def upload(i,df,name):
            inputs.nth(i).set_input_files(dict(name=name+".csv",mimeType="text/csv",buffer=csv_bytes(df)))
        upload(1,c.iloc[:20],"calendar")
        for s,name in [("缺失样例","missing"),("异常样例","abnormal"),("正常样例","normal")]:
            upload(0,example(s,f,c)[0],name)
            see({"missing":"缺少时段","abnormal":"非法或空白人数","normal":"质量检查通过"}[name])
            shot(name)
        click("载入本次会话")
        see("当前分析与次日预测已使用")
        click("智能预测")
        click("次日预测")
        see("2025-09-21")
        generate()
        temp=download("下载预测 CSV")
        assert len(temp)==48 and temp.日期.eq("2025-09-21").all()
        click("数据管理")
        click("清除会话数据")
        expect(label("清除会话数据")).to_have_count(0)
        click("备餐辅助")
        see("尚无匹配的预测")
    click("客流分析")
    see("半小时客流热力图")
    shot("analysis",5)
    click("智能预测")
    click("历史回放")
    see("当日评价")
    shot("replay",1)
    click("固定模型")
    see("训练截止 2025-12-15")
    click("实验评估")
    see("2/5 个种子改善")
    shot("evaluation",1)
    click("考试日期")
    see("五个数据种子的稳定性")
    click("次日预测")
    see("2025-12-30")
    generate()
    shot("forecast",1)
    df=download("下载预测 CSV")
    assert df.模型.eq("C").all() and df.日期.eq("2025-12-30").all() and len(df)==48
    click("备餐辅助")
    see("全天建议")
    slider=p.get_by_role("slider")
    slider.press("ArrowRight")
    see("系数 1.05")
    slider.press("ArrowRight")
    see("系数 1.10")
    shot("meals",1)
    plan=download("下载备餐计划 CSV")
    assert len(plan)==48 and plan.份量系数.eq(1.10).all()
    assert df.预测人次.equals(plan.预测人次)
    assert plan.建议份数.eq((df.预测人次*110+99)//100).all()
    print("forecast / plan",df.预测人次.sum(),plan.建议份数.sum(),flush=True)
    click("智能预测")
    click("B 基础特征")
    see("生成预测后")
    click("备餐辅助")
    see("尚无匹配的预测")
    click("智能预测")
    generate()
    assert download("下载预测 CSV").模型.eq("B").all()
    click("考试日")
    see("生成预测后")
    click("备餐辅助")
    see("尚无匹配的预测")
    if width==1440:
        click("智能预测")
        click("C 融合校历")
        for i in range(11):
            kind=["普通日期","考试日"][i%2]
            click(kind)
            see("生成预测后")
            elapsed=generate()
            timings.append(dict(trial=i,kind=kind,ms=elapsed))
    p.close()


def main():
    OUT.mkdir(exist_ok=True)
    env=os.environ.copy()
    env.pop("PYTHONPATH",None)
    child=subprocess.Popen([sys.executable,"-m","streamlit","run","v2/app_v2.py",
        "--server.address=127.0.0.1","--server.port=8576","--server.headless=true"],env=env)
    try:
        for _ in range(60):
            if child.poll() is not None:
                raise RuntimeError("端口或服务异常")
            try:
                if requests.get(URL+"/_stcore/health",timeout=.5).ok:
                    break
            except requests.ConnectionError:
                time.sleep(.2)
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel="msedge",headless=True)
            for size in [(1440,900),(1920,1080)]:
                exercise(browser,*size)
            print("Edge",browser.version,platform.platform(),sys.version)
            browser.close()
        times=pd.DataFrame(timings)
        times.to_csv(OUT/"edge.csv",index=False,lineterminator="\n")
        print(times.ms.iloc[1:].agg(["mean","median","max"]))
    finally:
        child.terminate()
        child.wait()


if __name__=="__main__":
    main()
