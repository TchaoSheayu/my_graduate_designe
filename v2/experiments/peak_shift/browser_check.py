"""Optional QA only. Run from repository root with Playwright on PYTHONPATH."""
import os
import platform
import subprocess
import sys
import time
from pathlib import Path


import requests
from playwright.sync_api import sync_playwright, expect



OUT=Path(__file__).parent/"evidence"
URL="http://127.0.0.1:8576"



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
    p.goto(URL)
    click("智能预测")
    see("当日评价")
    see("无特殊校历影响")
    shot("replay",1)
    click("实验评估")
    click("考试周峰值偏移专项实验")
    see("三情景模型对照")
    see("+0.714")
    shot("exam",1)
    click("全部测试日")
    see("+0.329")
    shot("all",1)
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
            for size in [(1600,1250)]:
                exercise(browser,*size)
            print("Edge",browser.version,platform.platform(),sys.version)
            browser.close()
    finally:
        child.terminate()
        child.wait()


if __name__=="__main__":
    main()
