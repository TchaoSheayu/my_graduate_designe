"""仅消费智能预测页的会话结果，系数变化不会调用模型。"""
import streamlit as st

from src.dashboard import read_pair, tomorrow
from src.meal_plan import meal_plan
from ui.charts import cards, chart, download


def show_meals():
    state = st.session_state
    guide = "请前往「智能预测」→「次日预测」，选择模拟校历并点击「生成次日预测」。"
    if "last_result" not in state:
        st.info(guide)
        return
    old, previous, kind, result = state.last_result
    source = state.get("history_source","内置数据")
    f,c = state.temp_pair if source=="会话临时数据" else read_pair()
    if (not old.equals(f) or not previous.equals(c) or kind != state.get("scenario")
            or len(c)<15):
        state.pop("last_result")
        st.warning("历史数据或校历已变化，或历史不足15天。" + guide)
        return
    date = tomorrow(f)
    st.caption(f"{date}　 /　 {source} · 模拟　 /　 {kind}　 /　 模型 C")
    left,right = st.columns([1,2],vertical_alignment="center")
    factor = left.slider("份量系数",0.80,1.30,1.00,0.05,format="%.2f")
    right.caption("每人次按一份标准餐估算，各半小时分别向上取整后汇总。仅用于模拟研究和辅助决策，不能等同于真实食堂的精确备餐需求。")
    plan, summary, peaks = meal_plan(result, round(factor,2))
    if not plan.日期.eq(date).all() or not plan.模拟校历.eq(kind).all():
        state.pop("last_result")
        st.warning("预测日期或模拟校历不匹配。" + guide)
        return
    plan["历史来源"] = source
    if plan.attrs["closed_nonzero"]:
        st.warning("停业时段存在非零预测，建议份数已置零，请复核：" +
                   "、".join(plan.attrs["closed_nonzero"]))
    cards([("全天建议",f"{plan.建议份数.sum():,} 份")] +
          [(row.餐次,f"{row.建议份数:,} 份") for row in summary.itertuples()])
    if not peaks:
        st.info("无客流高峰，营业时段建议份数为零。")
    chart("预测客流 · 阴影为连续达到餐次峰值 80% 的峰顶区间", plan, "时间",
          {"预测人次":"模型 C"}, height=230, peaks=peaks)
    st.dataframe(summary, hide_index=True, alt="三餐预测客流、左闭右开高峰区间和建议份数")
    st.caption("高峰区间含开始、不含结束。仅用于备餐展示，不改变实验评价。")
    download(plan,"下载完整备餐计划 CSV",f"meal-{date}.csv")
    st.subheader("分时段备餐建议")
    st.dataframe(plan, hide_index=True, height=320, alt="全天48个半小时时段的客流与备餐建议")
