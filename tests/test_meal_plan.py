import io
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config import ROOT
from src.dashboard import read_pair, replay, statistics
from src.meal_plan import clock, meal_plan


def example():
    return pd.DataFrame({"日期":"2025-12-30","时间":[clock(i) for i in range(48)],
                         "预测人次":0,"来源":"模拟","模拟校历":"普通日期"})


def test_contiguous_earliest_and_boundaries():
    f = example()
    f.loc[12:19,"预测人次"] = [80,100,100,80,79,100,0,90]
    f.loc[20:21,"预测人次"] = [100,80]
    f.loc[42:43,"预测人次"] = [80,100]
    plan,summary,peaks = meal_plan(f)
    assert peaks == {"早餐":(12,16),"午餐":(20,22),"晚餐":(42,44)}
    assert plan.index[plan.高峰标记=="是"].tolist()==[12,13,14,15,20,21,42,43]
    assert summary.高峰区间.tolist()==["06:00–08:00","10:00–11:00","21:00–22:00"]


def test_zero():
    plan,summary,peaks = meal_plan(example())
    assert not peaks and summary.高峰区间.eq("无客流高峰").all()
    assert plan.建议份数.sum()==0 and plan.高峰标记.eq("否").all()
    f,c = read_pair("正常样例")
    f["passenger_count"]=0
    assert all(t=="无客流高峰" for _,t,_ in statistics(f,c)[-1])


@pytest.mark.parametrize("factor,expected",[(0.8,80),(1,100),(1.1,110),(1.3,130)])
def test_exact_export(factor,expected):
    f = example()
    f["预测人次"] = 100
    f.loc[12,"预测人次"] = 1
    plan,summary,_ = meal_plan(f,factor)
    assert plan.loc[13,"建议份数"]==expected
    assert plan.loc[12,"建议份数"]==(1 if factor<=1 else 2)
    assert plan[plan.餐次=="停业"].建议份数.eq(0).all()
    assert plan.groupby("餐次").size().to_dict()=={"早餐":8,"午餐":10,"晚餐":14,"停业":16}
    assert summary.建议份数.sum()==plan.建议份数.sum()==31*expected+plan.loc[12,"建议份数"]
    for row in summary.itertuples():
        assert plan.loc[plan.餐次==row.餐次,"建议份数"].sum()==row.建议份数
    saved = pd.read_csv(io.BytesIO(plan.to_csv(index=False).encode("utf-8-sig")))
    assert len(saved)==48 and saved.结束时间.iloc[-1]=="24:00"


@pytest.mark.parametrize("bad",[-1,0.81,1.35,float("nan"),"x"])
def test_invalid(bad):
    with pytest.raises(ValueError):
        meal_plan(example(),bad)
    f = example().astype({"预测人次":"object"})
    f.loc[18,"预测人次"]=bad
    with pytest.raises(ValueError):
        meal_plan(f)


def test_incomplete_or_unordered():
    f = example()
    for wrong in [f.iloc[1:],f.iloc[::-1],f.drop(columns="时间")]:
        with pytest.raises(ValueError):
            meal_plan(wrong)


def test_bias():
    for mode in ("rolling","fixed"):
        for d in ("2025-12-16","2025-12-22"):
            df,scores = replay(mode,d)
            peaks = df[df.time_slot.isin([14,15,16,17,22,23,24,25,34,35,36,37])]
            for i,s in enumerate("ABC"):
                assert scores.高峰偏差.iloc[i]==round((peaks[s]-peaks.passenger_count).mean(),2)


def app():
    return AppTest.from_file(str(ROOT / "app.py"),default_timeout=20).run()


def go(t,page):
    t.sidebar.radio[0].set_value(page).run()
    assert not t.exception


def test_no_retrain_and_invalidation(monkeypatch):
    import src.dashboard as service
    t = app()
    go(t,"备餐辅助")
    assert t.info and not t.metric
    go(t,"智能预测")
    t.main.radio[0].set_value("次日预测").run()
    t.button[0].click().run()
    monkeypatch.setattr(service,"predict_day",lambda *args: pytest.fail("重新训练"))
    go(t,"备餐辅助")
    assert t.slider[0].value==1 and len(t.metric)==4
    t.slider[0].set_value(1.1).run()
    assert not t.exception and len(t.metric)==4
    go(t,"智能预测")
    t.main.radio[0].set_value("次日预测").run()
    t.main.radio[-1].set_value("考试日").run()
    go(t,"备餐辅助")
    assert t.info and not t.metric


def test_zero_and_bad_ui(monkeypatch):
    import src.dashboard as service
    monkeypatch.setattr(service,"forecast",lambda *args: example())
    t = app()
    go(t,"智能预测")
    t.main.radio[0].set_value("次日预测").run()
    t.button[0].click().run()
    assert t.metric[1].value=="无客流高峰"
    go(t,"备餐辅助")
    assert t.info and t.metric[0].value=="0 份"
    f,c,k,out = t.session_state["last_result"]
    out.loc[18,"预测人次"]=-1
    t.run()
    assert t.error and not t.metric
    out.loc[18,"预测人次"]=1
    out["日期"]="2025-12-31"
    t.run()
    assert t.warning and not t.metric
    t.session_state["last_result"] = (f,c,k,example())
    t.session_state["temp_pair"] = read_pair("正常样例")
    go(t,"客流分析")
    t.main.radio[0].set_value("会话临时数据").run()
    go(t,"备餐辅助")
    assert t.info and not t.metric
