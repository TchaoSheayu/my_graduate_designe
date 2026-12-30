"""Read-only sensitivity results, separate from the original holdout."""
from hashlib import sha256
from io import BytesIO

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .service import EXP
from .widgets import panel, plot, table, title

BASE = EXP/"peak_shift"
LABELS = {"S0":"S0 原始", "S1":"S1 提前 30 分钟", "S2":"S2 推迟 30 分钟"}
FIELDS = {"mae":"全天 MAE", "open_mae":"营业 MAE", "peak_mae":"高峰 MAE",
          "bias":"高峰偏差", "lunch_mae":"午餐 MAE", "lunch":"午餐峰时误差 / 分钟"}


def read(name):
    hashes = dict(line.split("  ")[::-1] for line in (BASE/"results.sha256").read_text().splitlines())
    path = f"results/{name}.csv"
    raw = (BASE/path).read_bytes()
    if sha256(raw).hexdigest() != hashes[path]:
        raise ValueError(f"专项结果摘要不匹配 {name}")
    return pd.read_csv(BytesIO(raw))


def show_shift():
    st.caption("7.5 人为控制实验 · 在有特殊校历影响的合成数据上，仅移动考试日午餐分布。五种子滚动均值，不代表真实学校规律。")
    scope = st.segmented_control("专项评价范围", ["考试日期","全部测试日"], default="考试日期", required=True)
    key = "exam" if scope=="考试日期" else "all"
    scores = read("summary")
    frame = scores[scores.scope==key].pivot(index=["scenario","scheme"],columns="metric",values="mean")
    gains = read("gain_summary")
    gains = gains[(gains.scope==key)&(gains.contrast=="B-C")].set_index(["scenario","metric"])
    with panel("shift_peak"):
        title("午餐峰时绝对误差", "分钟 · 越低越好")
        fig = go.Figure()
        for model in "ABC":
            y = frame.xs(model,level="scheme").lunch
            fig.add_bar(name=model,x=y.index.map(LABELS),y=y,text=y.round(2),textposition="auto")
        plot(fig,"三种情景下 A、B、C 午餐峰时绝对误差（分钟）",215)
        if key=="exam":
            st.write("提前和推迟时，B 与 C 的平均峰时误差均持平。C 的午餐人数误差略低，全天误差随方向变化。")
        for s in ("S1","S2"):
            t = gains.loc[(s,"lunch")]
            n = gains.loc[(s,"lunch_mae")]
            st.caption(f"{LABELS[s]}　·　B − C 峰时误差 {t['mean']:+.2f} 分钟（改善 {t.improved:.0f}/5）"
                       f"　·　午餐 MAE 差 {n['mean']:+.3f} 人次 / 半小时（改善 {n.improved:.0f}/5）")
    with panel("shift_table"):
        title("三情景模型对照","人次 / 半小时 · 高峰偏差为预测减模拟实际，峰时误差另计")
        view = frame[list(FIELDS)].reset_index()
        view["scenario"] = view.scenario.map(LABELS)
        table(view.rename(columns={"scenario":"情景","scheme":"模型",**FIELDS}).round(4),"五种子模型均值")
