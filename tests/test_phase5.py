from datetime import date

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config import ROOT
from src.dashboard import read_pair, inspect_pair, statistics, forecast, replay, TYPES


def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()


@pytest.mark.parametrize("name,msg", [("正常样例",""), ("缺失样例","缺少时段"), ("异常样例","重复时间")])
def test_management(name, msg):
    t = app()
    t.sidebar.radio[0].set_value("数据管理").run()
    t.main.radio[0].set_value(name).run()
    assert not t.exception
    if msg:
        assert msg in t.error[0].value
    else:
        assert t.success and "不足15天" in t.warning[0].value


def test_bad_input():
    f,c = read_pair()
    assert "缺少字段" in str(inspect_pair(f.drop(columns="time"),c)[0])
    assert "缺校历" in str(inspect_pair(f,c.iloc[1:])[0])
    f.loc[14, "passenger_count"] = 601
    assert len(inspect_pair(f,c)[1]) == 1
    with pytest.raises(ValueError,match="15天"):
        forecast(*read_pair("正常样例"),TYPES[0])
    with pytest.raises(ValueError):
        forecast(*read_pair("异常样例"),TYPES[0])
    with pytest.raises(ValueError):
        forecast(*read_pair(),"无效")


def test_home_filter():
    t = app()
    assert [m.value for m in t.metric][:3] == ["120 天","5,760 条","365,421"]
    t.sidebar.radio[0].set_value("客流分析").run()
    t.date_input[0].set_value((date(2025,12,22),date(2025,12,28))).run()
    assert not t.exception and t.metric[1].value == "400.3 人次"
    t.date_input[0].set_value((date(2025,12,22),)).run()
    assert t.info
    assert len(statistics(*read_pair("正常样例"))[4]) == 3


@pytest.mark.parametrize("mode",["rolling","fixed"])
def test_stored_results(mode):
    scores = pd.read_csv(ROOT / "results/test" / mode / "daily.csv")
    for d, rows in scores.groupby("date"):
        df, values = replay(mode,d)
        assert len(df)==48
        assert values["全天 MAE"].tolist()==rows.mae.round(2).tolist()
        assert values["高峰 MAE"].tolist()==rows.peak_mae.round(2).tolist()
        assert values["平均 / 分"].tolist()==rows.mean_minutes.round(2).tolist()


def test_next_day():
    f,c = read_pair()
    out = forecast(f,c,"普通日期")
    assert out.日期.eq("2025-12-30").all() and out.时间.nunique()==48
    assert out.预测人次.ge(0).all() and out.预测人次.iloc[:12].sum()==out.预测人次.iloc[44:].sum()==0
    assert set(out)=={"日期","时间","预测人次","模拟校历","模型","来源"}
    assert forecast(f.head(720), c.head(15),"校园活动日").日期.eq("2025-09-16").all()


def test_session_prediction(monkeypatch):
    import src.dashboard as service

    calls = []
    predict = service.predict_day

    def trace(train, day, scheme, params):
        calls.append((train.date.max(),day.date.min(),scheme))
        return predict(train,day,scheme,params)

    monkeypatch.setattr(service, "predict_day", trace)
    t = app()
    t.sidebar.radio[0].set_value("智能预测").run()
    assert not calls
    t.main.radio[0].set_value("次日预测").run()
    t.button[0].click().run()
    t.run()
    assert not t.exception and len(t.metric)==3
    assert calls==[("2025-12-29","2025-12-30","C")]
    t.main.radio[-1].set_value("放假日").run()
    assert not t.metric and len(calls)==1
