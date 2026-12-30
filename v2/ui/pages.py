from hashlib import sha256

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard import statistics, tomorrow, TYPES
from src.meal_plan import meal_plan
from . import service as svc
from .widgets import BLUE, GOLD, TEAL, curve, download, panel, plot, table, tiles, title

state = st.session_state


@st.cache_data(max_entries=1,show_spinner=False)
def official():
    return svc.pair()


@st.cache_data(max_entries=6,show_spinner=False)
def frozen(name):
    return svc.read_csv(svc.HOLD/f"{name}.csv")


def invalidate():
    state.pop("prediction",None)


def active():
    return state.temporary if state.source==svc.TEMP else official()


def load_pair(flow=None,cal=None):
    invalidate()
    if flow is None:
        state.pop("temporary",None)
        state.source=svc.BUILTIN
    else:
        state.temporary=(flow,cal)
        state.source=svc.TEMP
    state.pop("range",None)


def peaks_list(peaks):
    st.html("".join(f'<div class="score"><div><span class="chip">{name}</span>{when}</div>'
                    f'<b>{n:.1f} 人次</b></div>' for name,when,n in peaks))


def home():
    f,c=official()
    daily,hourly,_,_,peaks=statistics(f,c)
    tiles([("覆盖天数",len(c),"天"),("半小时记录",f"{len(f):,}","条"),
           ("累计客流",f"{f.passenger_count.sum():,}","人次"),
           ("日均客流",f"{daily.passenger_count.mean():,.2f}","人次")])
    a,b=st.columns([1.9,1],gap="medium")
    with a:
        with panel("trend"):
            title("每日客流趋势","09/01 – 12/29　·　人次")
            curve(daily,{"passenger_count":"日客流"},"正式合成数据每日客流总量",228,dates=True)
        with panel("shape"):
            title("典型分时曲线","全期同槽均值　·　人次")
            curve(hourly,{"passenger_count":"平均客流"},"半小时平均客流及三餐峰位",207)
    with b:
        with panel("peaks"):
            title("三餐高峰","平均曲线峰顶")
            peaks_list(peaks)
            st.caption("时间为峰值半小时的起点")
        with panel("model"):
            title("独立测试","42_on　·　逐日滚动")
            st.caption("12/16 – 12/29　全天 MAE（人次）")
            scores=svc.historical(frozen("metrics"))
            names={"A":"上周同期","B":"基础特征","C":"融合校历"}
            st.html("".join(f'<div class="score"><div><span class="chip">{r.scheme}</span>'
                            f'{names[r.scheme]}</div><b>{r.mae:.4f}</b></div>' for r in scores.itertuples()))
            st.caption("默认模型 C · 训练截止为各预测日前一天")
    st.caption("正式主样本 42_on · 2025-09-01 至 2025-12-29　｜　首页不随临时导入切换。")


def manage():
    with panel("import"):
        title("数据来源","V2.0 · 仅当前会话")
        source=st.segmented_control("查看数据",[svc.BUILTIN,"正常样例","缺失样例","异常样例","上传 CSV"],
                                    default=svc.BUILTIN,required=True,label_visibility="collapsed")
        f,c=official()
        if source==svc.BUILTIN:
            st.caption("42_on · 参考 Meng 等（2025）公开三餐统计，规模与校历影响为模拟假设。ZHAW 仅供午餐对照。")
        elif source=="上传 CSV":
            st.caption("仅接受内置模板的 UTF-8 CSV，每份不超过 5 MB。使用相同模拟校历范围内的连续整天，不写入正式数据。")
            a,b=st.columns(2)
            files=[a.file_uploader("客流 CSV",type="csv"),b.file_uploader("校历 CSV",type="csv")]
            if not all(files):
                st.info("请选择客流和对应校历两个文件。")
                return
            f,c=[svc.parse(file.getvalue()) for file in files]
        else:
            f,c=svc.example(source,f,c)
        errors,warnings=svc.inspect(f,c)
        if errors:
            st.error("校验未通过 · "+"；".join(errors[:8]))
        else:
            st.success(f"质量检查通过　 ·　 {len(f):,} 条客流记录　 /　 {len(c)} 个校历日")
            if len(c)<15:
                st.warning("历史不足 15 天，仅可分析，不能生成次日预测。")
        if not warnings.empty:
            with st.expander(f"超过 600 人次的时段共 {len(warnings)} 个，保留原值，请复核"):
                table(warnings,"超过客流提示线的记录")
        with st.container(horizontal=True):
            if source!=svc.BUILTIN and not errors:
                st.button("载入本次会话",type="primary",on_click=load_pair,args=(f,c))
            if "temporary" in state:
                st.button("清除会话数据",on_click=load_pair)
        if state.source==svc.TEMP:
            st.caption("当前分析与次日预测已使用会话临时数据。可在侧栏切换。")
    with panel("preview"):
        left,right=st.columns([3,1],vertical_alignment="center")
        name=left.segmented_control("预览表",["客流明细","模拟校历"],default="客流明细",
                                    required=True,label_visibility="collapsed")
        frame=f if name=="客流明细" else c
        if source!="上传 CSV" or not errors:
            with right:
                download(frame,"下载"+name,"v2-"+name)
        table(frame,"当前所选"+name,318)


def analyze():
    f,c=active()
    start,end=map(lambda date:pd.Timestamp(date).date(),[c.date.min(),c.date.max()])
    a,b=st.columns([1,1],vertical_alignment="bottom")
    dates=a.date_input("统计日期范围",(start,end),min_value=start,max_value=end,format="YYYY-MM-DD",
                       key="range")
    b.caption(f"历史来源 · {state.source}　｜　星期客流按完整日期求平均")
    if len(dates)!=2:
        st.info("请选定结束日期。")
        return
    f=f[f.date.between(*map(str,dates))]
    c=c[c.date.isin(f.date)]
    daily,hourly,week,curves,peaks=statistics(f,c)
    a,b=st.columns([1.35,1])
    with a, panel("weekday"):
        title("星期客流分布","日均人次")
        fig=go.Figure(go.Bar(x=week.星期,y=week.passenger_count,marker_color=[
            GOLD if w>=5 else TEAL for w in week.weekday],text=week.passenger_count.round().astype(int),
            textposition="outside",cliponaxis=False))
        fig.update_yaxes(range=[0,max(1,week.passenger_count.max()*1.2)])
        plot(fig,"周一至周日的平均日客流",196)
    with b, panel("share"):
        title("三餐占比","区间累计")
        sums=[f.loc[f.time_slot.between(lo,hi),"passenger_count"].sum() for lo,hi in [(12,19),(20,29),(30,43)]]
        if sum(sums):
            fig=go.Figure(go.Pie(labels=["早餐","午餐","晚餐"],values=sums,sort=False,hole=.58,
                          textinfo="percent",textposition="inside",marker_colors=[TEAL,BLUE,GOLD]))
            fig.update_layout(legend=dict(orientation="v",x=.85,y=.5,yanchor="middle"))
            plot(fig,"早午晚累计人次占比",196,False)
        else:
            st.info("区间内没有客流，无法计算占比。")
    with panel("heat"):
        title("半小时客流热力图","星期 × 时段　·　平均人次")
        matrix=f.merge(c[["date","weekday"]]).pivot_table(index="weekday",columns="time",values="passenger_count")
        fig=go.Figure(go.Heatmap(z=matrix.to_numpy(),x=matrix.columns,y=["周"+"一二三四五六日"[w] for w in matrix.index],
                      colorscale=["#eef5f6","#a3e3d8","#30b3a5","#00615d"],zmin=0,
                      hovertemplate="%{y} %{x} · %{z:.1f} 人次<extra></extra>",colorbar=dict(thickness=10)))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(type="category",dtick=4)
        plot(fig,"选定日期内各星期同一半小时的客流强度",227,False)
    a,b=st.columns([1.6,1])
    with a,panel("groups"):
        title("日型分时比较","考试与周末可能重叠")
        curve(curves,{k:k for k in curves.columns[1:]},"不同模拟日型的分时均值")
    with b,panel("tops"):
        title("三餐高峰","区间平均")
        peaks_list(peaks)
    with panel("days"):
        title("每日客流趋势","人次")
        curve(daily,{"passenger_count":"合计"},"范围内每日模拟人次",dates=True)


def predict():
    st.caption("A 上周同期实验基线　·　B 基础时序特征模型　·　C 融合特殊校历特征模型")
    view=st.segmented_control("预测工作区",["历史回放","次日预测","实验评估"],default="历史回放",
                              required=True,key="view",persist_state="session",label_visibility="collapsed")
    if view=="次日预测":
        forecast_page()
        return
    st.caption("V2.0 合成数据　·　独立测试 2025-12-16 至 12-29　·　与会话上传数据无关")
    if view=="历史回放":
        replay()
    else:
        evaluate()


def replay():
    st.caption("7.3 正式实验 ed9dfed · 开关控制生成时是否施加特殊日期效应，两组均保留校历标签。")
    a,b,c=st.columns([1,1,1.6])
    data=frozen("predictions")
    date=a.selectbox("预测日期",sorted(data.date.unique()))
    mode=b.segmented_control("训练方式",list(svc.MODES),format_func=svc.MODES.get,default="rolling",required=True)
    scenario=c.segmented_control("校历影响",["on","off"],format_func=svc.SCENARIOS.get,default="on",required=True)
    sub=svc.historical(data,scenario,mode,day=date)
    row=sub.iloc[0]
    with panel("replay"):
        title("实际与预测客流",f"42_{scenario}　·　训练截止 {row.train_end}　·　{row.train_n:,} 条训练记录")
        curve(sub,{"passenger_count":"模拟实际","A":"A 上周同期","B":"B 基础特征","C":"C 融合校历"},
              "指定日期模拟实际客流与三种冻结预测对照",282)
    with panel("daily"):
        title("当日评价","人数误差按人次计，峰时误差按分钟计")
        daily=svc.historical(frozen("daily"),scenario,None,day=date)
        df=daily[["mode",*svc.COLUMNS]].rename(columns={"mode":"训练",**svc.COLUMNS})
        df["训练"]=df["训练"].map(svc.MODES)
        table(df.round(3),"滚动和固定模型当日各项误差")
        st.caption("固定高峰评价窗口 07–09、11–13、17–19 时。高峰偏差 = 预测 − 模拟实际。固定模型仍使用截至昨日的历史特征。")


def evaluate():
    if st.toggle("考试周峰值偏移专项实验",key="shift_view"):
        from .shift import show_shift
        show_shift()
        return
    st.caption("7.3 正式实验 ed9dfed　·　MAE 与高峰偏差单位为人次 / 半小时，峰时误差单位为分钟。")
    scope=st.segmented_control("评价范围",["全部测试日","考试日期"],default="全部测试日",required=True)
    key="all" if scope=="全部测试日" else "exam"
    with panel("model_compare"):
        title("模型表现 · 种子 42","滚动截至预测前一天，固定截至 12 月 15 日")
        flag=st.segmented_control("模拟校历影响",["on","off"],format_func=svc.SCENARIOS.get,default="on",required=True)
        data=svc.historical(frozen("metrics"),flag,None,key)
        frame=data[["mode",*svc.COLUMNS]].rename(columns={"mode":"训练",**svc.COLUMNS})
        frame["训练"]=frame["训练"].map(svc.MODES)
        table(frame.round(4),"种子42两种训练方式下 A、B、C 的冻结评价")
    with panel("gain"):
        title("加入校历特征后的变化","滚动实验　·　B 全天 MAE − C 全天 MAE")
        g=frozen("gains")
        changes=g[(g["mode"]=="rolling") & (g.scope==key) & (g.contrast=="B-C")].pivot(
            index="seed",columns="scenario",values="mae")
        fig=go.Figure()
        for label,color in zip(["on","off"],[TEAL,GOLD]):
            fig.add_bar(x=changes.index.astype(str),y=changes[label],name=svc.SCENARIOS[label],
                        marker_color=color,text=changes[label].round(4),textposition="auto")
        fig.update_xaxes(type="category")
        fig.update_yaxes(tickformat=".2f")
        plot(fig,"各数据种子开关校历影响后 B 与 C 全天误差之差",230,False)
        st.caption(f"正数表示 C 误差更低。有影响时 {int((changes.on>0).sum())}/5 个种子改善，"
                   f"无影响时 {int((changes.off>0).sum())}/5 个种子改善。关闭影响仍保留校历标签。")
    with panel("stability"):
        title("五个数据种子的稳定性","固定超参数 · 滚动训练 · 全天 MAE")
        stats=frozen("stability")
        view=stats[(stats.metric=="mae") & (stats.scope==key)].copy()
        view["scenario"]=view.scenario.map(svc.SCENARIOS)
        table(view.drop(columns=["scope","metric"]).rename(columns=dict(scenario="校历影响",scheme="模型",
              count="种子数",mean="均值",std="样本标准差",min="最小",max="最大")).round(4),"多种子全天误差统计")


def signature():
    f,c=active()
    return state.source,state.model,state.kind,tomorrow(f),sha256(svc.csv_bytes(f)+svc.csv_bytes(c)).hexdigest()


def result():
    saved=state.get("prediction")
    if saved and saved[0]==signature():
        return saved[1]
    invalidate()
    return None


def forecast_page():
    f,c=active()
    with panel("inputs"):
        title("次日预测设置",f"{state.source}　·　训练截止 {f.date.max()}　·　目标 {tomorrow(f)}")
        a,b=st.columns([1,1.3])
        scheme=a.segmented_control("预测模型",["C","B"],format_func=lambda x:{"B":"B 基础特征","C":"C 融合校历"}[x],
                                   key="model",required=True,persist_state="session",on_change=invalidate)
        kind=b.segmented_control("已知模拟校历",TYPES,key="kind",required=True,persist_state="session",on_change=invalidate)
        st.caption("按当前历史重新拟合 V2 冻结参数模型。一次输出 48 个时段，不提供未来实测值或误差。B 不使用特殊校历。")
        if len(c)<15:
            st.warning("历史不足 15 天，请在数据管理中导入更多连续历史记录。")
        if st.button("生成次日预测",type="primary",icon=":material/play_arrow:",disabled=len(c)<15):
            invalidate()
            with st.spinner("正在构造历史特征并训练模型…"):
                pred=svc.forecast(f,c,kind,scheme,state.source)
            state.fits+=1
            state.prediction=signature(),pred
    pred=result()
    if pred is None:
        st.info("生成预测后，可前往「备餐辅助」调整份量系数。")
        return
    _,summary,spans=meal_plan(pred)
    tiles([("预计全天客流",f"{pred.预测人次.sum():,}","人次")]+
          [(r.餐次,f"{r.预测人次:,}","人次") for r in summary.itertuples()])
    with panel("forecast"):
        title("次日分时预测",f"模型 {scheme}　·　{kind}　·　人次")
        curve(pred,{"预测人次":"次日预测"},"未来48时段模拟预测人次，阴影为动态高峰",247,spans=spans)
        st.caption("阴影为各餐连续达到峰顶 80% 的动态区间，仅用于备餐。")
        download(pred,"下载预测 CSV","forecast-"+tomorrow(f))
        with st.expander("查看 48 个时段"):
            table(pred,"次日预测明细")


def meals():
    pred=result()
    if pred is None:
        st.info("尚无匹配的预测。请前往「智能预测」→「次日预测」，选择模型和校历并生成预测。")
        return
    r=pred.iloc[0]
    with panel("factor"):
        title(f"{r.日期} 备餐计划",f"{state.source}　·　模型 {r.模型}　·　{r.模拟校历}　·　训练截止 {r.训练截止}")
        a,b=st.columns([1,1.55],vertical_alignment="center")
        factor=round(a.slider("份量系数",.8,1.3,1.,.05,format="%.2f"),2)
        b.caption("以一人次对应一份标准餐为假设，按半小时向上取整后累加。仅作模拟辅助，不能等同真实需求。")
    plan,summary,spans=meal_plan(pred,factor)
    plan["模型"],plan["历史来源"],plan["版本"]=r.模型,state.source,"V2.0"
    if plan.attrs["closed_nonzero"]:
        st.warning("停业时段存在非零预测，已将对应份数设为零。")
    if not spans:
        st.info("无客流高峰")
    tiles([("全天建议",f"{plan.建议份数.sum():,}","份")]+
          [(row.餐次,f"{row.建议份数:,}","份") for row in summary.itertuples()])
    a,b=st.columns([1.5,1])
    with a,panel("meal_curve"):
        title("动态高峰",f"预计全天 {pred.预测人次.sum():,} 人次")
        curve(plan,{"预测人次":"预测客流"},"三餐预测客流及连续高峰区间",215,spans=spans)
    with b,panel("interval"):
        title("高峰区间","含起点，不含结束")
        table(summary,"三餐预测人次、区间与份数")
        st.caption("连续达到各餐峰值的 80%，与实验固定窗口分开。")
    with panel("details"):
        a,b=st.columns([2,1],vertical_alignment="center")
        with a:
            title("分时段建议",f"48 条　·　系数 {factor:.2f}")
        with b:
            download(plan,"下载备餐计划 CSV","meal-"+r.日期)
        table(plan,"完整备餐明细",310)
