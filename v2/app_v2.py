"""Run from repository root: python -m streamlit run v2/app_v2.py"""
import streamlit as st

from v2.ui import pages
from v2.ui.widgets import icon
from v2.ui.service import BUILTIN, TEMP, V2

st.set_page_config(page_title="膳时 · 校园食堂运营台",page_icon=":material/restaurant:",
                   layout="wide",initial_sidebar_state="expanded")
st.html(V2/"ui/style.css")
state = st.session_state
menus = [
    ("首页仪表盘","dashboard","正式合成数据概览",pages.home),
    ("数据管理","database","预览数据、核查质量与临时导入",pages.manage),
    ("客流分析","bar_chart","按日期、星期和餐次查看客流分布",pages.analyze),
    ("智能预测","query_stats","查看冻结实验，或根据当前历史生成次日预测",pages.predict),
    ("备餐辅助","restaurant","根据次日预测估算半小时备餐份数",pages.meals)]
for key, value in dict(page=0,source=BUILTIN,model="C",kind="普通日期",fits=0).items():
    state.setdefault(key,value)


def navigate(idx):
    state.page = idx


with st.sidebar:
    logo = icon("""<svg width="46" height="46" viewBox="0 0 48 48" aria-hidden="true">
    <rect width="48" height="48" rx="13" fill="#29c3ae"/>
    <path d="M9 26h30q-2 12-15 12T9 26" fill="#102d38"/>
    <path d="M15 21v-6m9 6V9m9 12v-9" stroke="#102d38" stroke-width="4" stroke-linecap="round"/>
    </svg>""")
    st.html(f"""<div class="brand">{logo}<div><strong>膳时运营台</strong><small>CAMPUS DINING</small></div></div>""")
    st.caption("工作空间")
    with st.container(key="rail",gap="xsmall"):
        for i,(name,icon,_,_) in enumerate(menus):
            st.button(name,icon=f":material/{icon}:",width="stretch",key=f"nav{i}",
                      type="primary" if state.page==i else "secondary",on_click=navigate,args=(i,))
    st.divider()
    if "temporary" in state:
        st.selectbox("分析与次日预测来源",[BUILTIN,TEMP],key="source",on_change=pages.invalidate)
    st.html(f"""<div class="aside-note">当前历史来源<br><b>{state.source}</b><br>
    {pages.active()[1].date.min()} 至 {pages.active()[1].date.max()}</div>""")
    st.divider()
    st.html('<div class="aside-note"><b>V2.0　模拟研究</b><br>公开统计参考的合成数据<br>仅用于研究与辅助决策</div>')

name,_,description,render = menus[state.page]
st.html(f'<div class="topline"><div><div class="headline" role="heading" aria-level="1">{name}</div><div class="subtitle">{description}</div></div>'
        '<div class="stamp">V2.0　·　合成数据</div></div>')
try:
    render()
except (ValueError,FileNotFoundError,KeyError) as exc:
    st.error(f"无法处理当前数据，请检查文件及输入条件。{exc}")
