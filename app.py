import io
from datetime import date as calendar_date
import pandas as pd
import streamlit as st

from config import ROOT
from src.dashboard import read_pair, inspect_pair, statistics, replay, forecast, tomorrow, TYPES
from ui.charts import cards, chart, download, TEAL
from src.meal_plan import meal_plan
from ui.meals import show_meals

st.set_page_config(page_title="校园食堂 · 客流预测", page_icon="🍚", layout="wide")
st.markdown("""<style>
.block-container{padding-top:2.2rem;padding-bottom:3rem;max-width:1480px}
[data-testid="stHeader"]{background:transparent}
[data-testid="stMetric"],[data-testid="stVerticalBlockBorderWrapper"]{background:white;border-radius:14px}
[data-testid="stMetricValue"]{color:#086e67;font-weight:650}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:11px 14px;border-radius:10px;width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#d2e9e5;color:#006056}
[data-testid="stSidebar"] [role="radiogroup"] p{font-size:17px;font-weight:600}
h1{font-size:1.95rem!important}
</style>""",unsafe_allow_html=True)
with st.sidebar:
    st.markdown("## :material/restaurant:  校园食堂")
    st.caption("分时客流预测系统")
    st.divider()
    page = st.radio("功能导航", ["首页仪表盘","数据管理","客流分析","智能预测","备餐辅助"], label_visibility="collapsed")
    st.divider()
    st.badge("模拟数据 · 研究演示", color="green")
    st.caption("统计粒度　30 分钟\n\n营业时间　06:00 – 22:00")
    if "temp_pair" in st.session_state:
        st.caption("已载入临时数据，可在分析和次日预测中选择。")
st.title(page)


def invalidate():
    st.session_state.pop("last_result", None)


def source():
    if "temp_pair" in st.session_state:
        if st.radio("历史数据", ["内置数据","会话临时数据"], horizontal=True, key="history_source",
                    persist_state="session", on_change=invalidate) == "会话临时数据":
            return st.session_state.temp_pair
    return read_pair()


def home():
    f,c = read_pair()
    d,h,_,_,_ = statistics(f,c)
    st.caption(f"内置模拟数据　 /　 {c.date.min()} 至 {c.date.max()}　 /　 每日 48 个时段")
    cards([("覆盖天数",f"{len(c)} 天"),("客流记录",f"{len(f):,} 条"),
           ("总客流（人次）",f"{f.passenger_count.sum():,}"),("日均客流（人次）",f"{d.passenger_count.mean():,.1f}")])
    left,right = st.columns([1.35,1])
    with left:
        chart("每日客流趋势",d,"date",{"passenger_count":"当日客流"})
    with right:
        chart("典型分时曲线 · 各时段均值",h,"time",{"passenger_count":"平均客流"})
    st.subheader("模型 C · 独立测试概览")
    st.caption("梯度提升树  /  13 项时序与校历特征  /  逐日滚动训练  /  2025-12-16 至 12-29（模拟）")
    scores = pd.read_csv(ROOT / "results/test/rolling/metrics.csv")
    m = scores.query("scope == 'all' and scheme == 'C'").iloc[0]
    cards([("全天 MAE（人次）",f"{m.mae:.2f}"),("高峰 MAE（人次）",f"{m.peak_mae:.2f}"),
           ("三餐平均峰值时间误差",f"{m.mean_minutes:.2f} 分钟")])


def manage():
    st.caption("仅支持项目模拟 CSV 模板。内置数据严格比对预设校历，导入数据须为相同校历范围内的连续整天。")
    option = st.radio("数据来源",["内置数据","正常样例","缺失样例","异常样例","上传 CSV"],horizontal=True)
    if option == "上传 CSV":
        st.info("使用 UTF-8 编码，每个文件不超过 5 MB。只在当前会话使用，不写入实验目录。")
        a,b = st.columns(2)
        files = [a.file_uploader("客流 CSV",type="csv"),b.file_uploader("校历 CSV",type="csv")]
        if not all(files):
            st.warning("请同时选择客流及对应校历文件。")
            return
        try:
            f,c = [pd.read_csv(io.BytesIO(file.getvalue())) for file in files if file is not None]
        except (ValueError,UnicodeError):
            st.error("文件为空、编码或 CSV 结构错误，请按内置模板重新导出。")
            return
    else:
        f,c = read_pair(option)
    errors, warnings = inspect_pair(f,c)
    cards([("客流记录",f"{len(f):,} 条"),("校历记录",f"{len(c)} 条"),("极端值（>600 人次）",len(warnings))])
    if errors:
        st.error("校验未通过　·　" + "；".join(errors))
    else:
        st.success("质量检查通过 · 日期匹配，时段完整")
        if len(c)<15:
            st.warning("历史不足15天，仅可用于数据查看与分析。")
        if option != "内置数据" and st.button("载入本次会话",type="primary"):
            st.session_state.temp_pair = (f,c)
            invalidate()
            st.success("已载入，可在客流分析或次日预测中选择。")
    if not warnings.empty:
        st.warning("存在超过600人次的时段，请人工复核。未删除或改写记录。")
        st.dataframe(warnings,hide_index=True)
    if "temp_pair" in st.session_state and st.button("清除会话临时数据"):
        del st.session_state.temp_pair
        invalidate()
        st.session_state.pop("history_source", None)
        st.rerun()
    for tab, frame, name in zip(st.tabs(["客流明细","模拟校历"]),[f,c],["客流","校历"]):
        with tab:
            st.dataframe(frame,hide_index=True,width="stretch",height=310)
            download(frame,"下载"+name+" CSV",name+".csv")


def analyze():
    f,c = source()
    first,last = calendar_date.fromisoformat(c.date.min()), calendar_date.fromisoformat(c.date.max())
    dates = st.date_input("选择分析日期范围 · 模拟数据", (first,last), min_value=first,max_value=last,
                          format="YYYY-MM-DD",key=f"dates-{first}-{last}")
    if len(dates)!=2:
        st.info("请选择起止日期。")
        return
    a,b = map(str,dates)
    d,h,w,compare,peaks = statistics(f[f.date.between(a,b)], c[c.date.between(a,b)])
    cards([(meal+"峰值 · "+time,f"{n:,.1f} 人次") for meal,time,n in peaks])
    st.caption("峰值取所选日期的半小时平均曲线，出现并列时取最早时段。")
    left,right = st.columns(2)
    with left:
        chart("每日总客流",d,"date",{"passenger_count":"客流"},height=210)
        chart("半小时平均客流",h,"time",{"passenger_count":"平均人次"},height=220)
    with right:
        chart("各星期日均客流",w,"星期",{"passenger_count":"平均人次"},bar=True,height=210)
        chart("日期类型 · 分时均值",compare,"time",{k:k for k in compare.columns[1:]},height=220)
    st.caption("周末含考试周末。缺少样本的类型不显示。")


def playback():
    st.caption("第四阶段冻结结果 · 模拟独立测试集 · 仅查阅，不重新训练")
    a,b = st.columns(2)
    mode = a.radio("实验方式",["滚动训练","固定模型"],horizontal=True)
    date = b.selectbox("回放日期",pd.date_range("2025-12-16",periods=14).strftime("%Y-%m-%d").tolist())
    df,scores = replay("rolling" if mode=="滚动训练" else "fixed", date)
    chart(f"{date}　·　48 时段客流对比",df,"time",{"passenger_count":"模拟实际","A":"A 上周同期","B":"B 基础树","C":"C 校历树"},
          colors=["#162d42","#db8024","#5765c6",TEAL],height=315)
    st.caption(f"训练截止 {df.train_end.iloc[0]}　·　MAE、高峰偏差单位为人次，偏差为预测减实际。峰值时间误差单位为分钟。")
    st.dataframe(scores,hide_index=True,width="stretch")
    with st.expander("查看逐时段明细"):
        st.dataframe(df[["time","passenger_count","A","B","C"]].rename(columns={"time":"时间","passenger_count":"模拟实际"}),hide_index=True)


def future():
    f,c = source()
    date = tomorrow(f)
    st.caption(f"模拟预测　/　历史截止 {f.date.max()}　/　目标日期 {date}　/　模型 C")
    if len(c)<15:
        st.error("历史不足15天，需14天预热和至少1天训练。请在数据管理中载入更长的连续历史。")
        return
    kind = st.radio("次日已知模拟校历",TYPES,horizontal=True,key="scenario",persist_state="session",on_change=invalidate)
    st.caption("星期由日期确定。普通日期按星期区分教学日与周末，特殊情景仅用于本次预测。")
    if st.button("生成次日预测",type="primary",icon=":material/insights:"):
        invalidate()
        with st.spinner("使用冻结参数训练模型 C…"):
            result = forecast(f,c,kind)
            st.session_state.last_result = (f,c,kind,result)
    if "last_result" in st.session_state:
        old,calendar,choice,out = st.session_state.last_result
        if kind==choice and f.equals(old) and c.equals(calendar):
            _,_,intervals = meal_plan(out)
            peak = out.loc[out.预测人次.idxmax()]
            cards([("预计全天客流",f"{out.预测人次.sum():,} 人次"),("最高峰时间",peak.时间 if peak.预测人次 else "无客流高峰"),
                   ("最高半小时客流",f"{peak.预测人次} 人次")])
            chart(date+" · "+kind+" · 48 时段预测",out,"时间",{"预测人次":"模型 C"},height=260,peaks=intervals)
            st.caption("阴影表示各餐连续高峰。可前往「备餐辅助」调整份量系数。")
            download(out,"下载预测 CSV",f"forecast-{date}.csv")
            with st.expander("查看预测明细"):
                st.dataframe(out,hide_index=True)
            return
    st.info("点击生成后一次预测次日全部48个半小时时段。")


try:
    if page=="首页仪表盘":
        home()
    elif page=="数据管理":
        manage()
    elif page=="客流分析":
        analyze()
    elif page=="备餐辅助":
        show_meals()
    else:
        if st.radio("预测方式",["历史预测回放","次日预测"],horizontal=True,label_visibility="collapsed")=="历史预测回放":
            playback()
        else:
            future()
except (ValueError,KeyError,TypeError,IndexError,FileNotFoundError) as exc:
    st.error(f"无法处理数据，请检查字段、日期范围和对应校历。{exc}")
