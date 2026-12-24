"""可选 Windows 浏览器验收，需额外安装 Playwright 并启动本地应用。"""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/acceptance/browser"
OUT.mkdir(exist_ok=True, parents=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="msedge", headless=True)
    p = browser.new_page(viewport={"width":1500,"height":1030},locale="zh-CN")
    p.set_default_timeout(9000)
    p.goto(os.environ.get("GD_LOCAL_URL","http://127.0.0.1:8518"))

    def see(value):
        p.get_by_text(value,exact=False).first.wait_for(timeout=12000)

    def click(value):
        p.get_by_text(value,exact=True).first.click()
        p.wait_for_timeout(550)

    def shot(name):
        charts = {"home":2,"analysis":4,"replay":1,"forecast":1}
        if name in charts:
            expect(p.locator(".js-plotly-plot .cartesianlayer .subplot")).to_have_count(charts[name],timeout=15000)
        p.wait_for_timeout(850)
        assert not p.locator('[data-testid="stException"]').count()
        p.screenshot(path=OUT / (name+".png"),full_page=True)
        print(name, flush=True)

    see("独立测试概览")
    shot("home")
    click("数据管理")
    see("质量检查通过")
    shot("data")
    click("模拟校历")
    with p.expect_download() as dl:
        click("下载校历 CSV")
    assert len(dl.value.path().read_text(encoding="utf-8-sig").splitlines()) == 121
    click("客流明细")
    for title, msg in [("正常样例","历史不足15天"), ("缺失样例","缺少时段"), ("异常样例","重复时间")]:
        click(title)
        see(msg)
    shot("invalid")
    click("上传 CSV")
    see("客流 CSV")
    inputs = p.locator('input[type=file]')
    samples = ROOT / "data/samples"
    inputs.nth(1).set_input_files(samples / "calendar.csv")
    for file,msg in [("missing","缺少时段"),("abnormal","重复时间"),("normal","质量检查通过")]:
        inputs.first.set_input_files(samples / (file+".csv"))
        see(msg)
        p.wait_for_timeout(400)
        print("上传",file,msg,flush=True)
    with p.expect_download() as dl:
        click("下载客流 CSV")
    assert len(dl.value.path().read_text(encoding="utf-8-sig").splitlines()) == 49
    click("载入本次会话")
    see("已载入，可在")
    click("智能预测")
    click("次日预测")
    click("会话临时数据")
    see("历史不足15天")
    click("数据管理")
    click("清除会话临时数据")
    click("客流分析")
    see("半小时平均客流")
    shot("analysis")
    p.locator(".js-plotly-plot .nsewdrag").first.hover()
    p.locator(".hoverlayer text").first.wait_for(timeout=4000)
    p.mouse.move(2,2)
    click("智能预测")
    see("48 时段客流对比")
    click("固定模型")
    p.locator('[data-testid="stSelectbox"]').click()
    click("2025-12-22")
    see("2025-12-22　·")
    see("训练截止 2025-12-15")
    shot("replay")
    click("滚动训练")
    see("训练截止 2025-12-21")
    click("次日预测")
    see("2025-12-30")
    click("考试日")
    click("生成次日预测")
    see("预计全天客流")
    shot("forecast")
    with p.expect_download() as dl:
        click("下载预测 CSV")
    lines = dl.value.path().read_text(encoding="utf-8-sig").splitlines()
    assert len(lines)==49 and all("考试日" in line for line in lines[1:])
    click("普通日期")
    expect(p.get_by_text("预计全天客流")).to_have_count(0)
    print("Browser checks passed")
    browser.close()
