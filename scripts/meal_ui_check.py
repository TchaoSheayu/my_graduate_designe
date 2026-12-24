"""本机 Edge 验收。启动隔离实例，结束后关闭。"""
import csv
import subprocess
import sys
import time
from urllib.request import urlopen

from playwright.sync_api import sync_playwright, expect

from config import ROOT

url = "http://127.0.0.1:8526"
out = ROOT / "docs/screenshots"
server = subprocess.Popen([sys.executable,"-m","streamlit","run","app.py","--server.port=8526",
                           "--server.headless=true","--server.address=127.0.0.1"])
try:
    for _ in range(60):
        try:
            with urlopen(url+"/_stcore/health",timeout=1) as health:
                if health.status==200:
                    break
        except OSError:
            time.sleep(.3)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge",headless=True)
        p = browser.new_page(viewport={"width":1510,"height":1380},locale="zh-CN")
        p.set_default_timeout(15000)
        p.goto(url)

        def click(name):
            p.get_by_text(name,exact=True).first.click()
            p.wait_for_timeout(500)

        def shot(name):
            p.mouse.move(5,5)
            p.wait_for_timeout(750)
            assert not p.locator('[data-testid="stException"]').count()
            p.screenshot(path=out / (name+".png"),full_page=True)

        click("备餐辅助")
        p.get_by_text("请前往").wait_for()
        click("智能预测")
        p.locator(".js-plotly-plot .subplot").first.wait_for()
        shot("replay6")
        click("次日预测")
        click("考试日")
        click("生成次日预测")
        p.get_by_text("预计全天客流").wait_for()
        p.locator(".js-plotly-plot .subplot").first.wait_for()
        shot("forecast6")
        click("备餐辅助")
        p.get_by_text("全天建议").wait_for()
        expect(p.locator(".shapelayer path")).to_have_count(3)
        slider = p.get_by_role("slider")
        slider.press("ArrowRight")
        p.wait_for_timeout(500)
        slider.press("ArrowRight")
        p.get_by_text("3,812 份").wait_for()
        shot("meals")
        with p.expect_download() as dl:
            click("下载完整备餐计划 CSV")
        with dl.value.path().open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==48 and sum(int(r["建议份数"]) for r in rows)==3812
        assert all(r["份量系数"]=="1.10" for r in rows)
        click("智能预测")
        if not p.get_by_text("普通日期",exact=True).count():
            click("次日预测")
        click("普通日期")
        click("备餐辅助")
        p.get_by_text("请前往").wait_for()
        expect(p.get_by_text("全天建议")).to_have_count(0)
        browser.close()
        print("Edge OK: 3 peaks, factor 1.10, 48 rows, 3812 portions, invalidated")
finally:
    server.terminate()
    server.wait(timeout=15)
