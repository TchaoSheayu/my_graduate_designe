import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config import ROOT
from src.evaluation import metrics
from src.meal_plan import meal_plan
from v2.ui import service as svc


def start():
    return AppTest.from_file(str(ROOT/"v2/app_v2.py"),default_timeout=30).run()


def go(app,index):
    app.button(key=f"nav{index}").click().run()
    assert not app.exception and not app.error


def click(app,label):
    next(b for b in app.button if b.label==label).click().run()
    assert not app.exception


def test_frozen_sources():
    f,c=svc.pair()
    assert len(c)==120 and len(f)==5760 and f.passenger_count.sum()==262981
    assert f.passenger_count.sum()/len(c)==pytest.approx(2191.5083333)
    assert len(svc.inspect(f,c)[1])==4
    assert svc.params()==json.loads((svc.HOLD/"config.json").read_text(encoding="utf8"))["params"]
    assert svc.params()["n_estimators"]==100
    assert svc.params()["max_depth"]==3
    assert not svc.inspect(f,c)[0]


@pytest.mark.parametrize("kind,valid",[("正常样例",True),("缺失样例",False),("异常样例",False)])
def test_template(kind,valid):
    f,c=svc.example(kind,*svc.pair())
    imported=[svc.parse(svc.csv_bytes(df)) for df in (f,c)]
    errors,_=svc.inspect(*imported)
    assert bool(errors)!=valid
    if not valid:
        with pytest.raises(ValueError):
            svc.forecast(*imported,"普通日期")


def test_incomplete_and_bad_csv():
    f,c=svc.pair()
    assert svc.inspect(f.drop(columns="time"),c)[0]
    assert svc.inspect(f,c.iloc[1:])[0]
    with pytest.raises(ValueError):
        svc.parse(b"")
    with pytest.raises(ValueError):
        svc.parse(b"\xff\xff")
    with pytest.raises(ValueError,match="15"):
        svc.forecast(f.iloc[:672],c.iloc[:14],"普通日期")


@pytest.mark.parametrize("scheme",["B","C"])
def test_prediction_boundaries(monkeypatch,scheme):
    f,c=svc.pair()
    real=svc.predict_day
    def spy(train,x,name,params):
        assert train.date.max()=="2025-12-29" and len(train)==5088
        assert len(x)==48 and x.date.eq("2025-12-30").all()
        assert "passenger_count" not in x and x.is_exam_week.eq(1).all()
        assert train.date.max()<x.date.min() and name==scheme and params==svc.params()
        np.testing.assert_array_equal(x.lag_1d,f.passenger_count.tail(48))
        return real(train,x,name,params)
    monkeypatch.setattr(svc,"predict_day",spy)
    result=svc.forecast(f,c,"考试日",scheme)
    assert result.预测人次.ge(0).all() and result.模型.eq(scheme).all()
    assert result.预测人次.iloc[[*range(12),*range(44,48)]].eq(0).all()
    plan,_,_=meal_plan(result,1.10)
    assert plan.建议份数.eq((result.预测人次*110+99)//100).all()


@pytest.mark.parametrize("mode",["fixed","rolling"])
@pytest.mark.parametrize("flag",["on","off"])
def test_score_replay(mode,flag):
    pred=svc.historical(svc.read_csv(svc.HOLD/"predictions.csv"),flag,mode)
    assert len(pred)==672
    scores=svc.read_csv(svc.HOLD/"metrics.csv")
    for scope in ["all","exam"]:
        sub=pred if scope=="all" else pred[pred.is_exam_week==1]
        assert len(sub)==(672 if scope=="all" else 336)
        for row in svc.historical(scores,flag,mode,scope).itertuples():
            for k,v in metrics(sub,row.scheme).items():
                assert v==pytest.approx(getattr(row,k))


def test_evaluation_display():
    app=start()
    assert not app.exception
    go(app,3)
    app.segmented_control(key="view").set_value("实验评估").run()
    assert not app.exception
    for idx,scope in enumerate(["all","exam"]):
        app.segmented_control[1].set_value(["全部测试日","考试日期"][idx]).run()
        for flag in ["on","off"]:
            app.segmented_control[2].set_value(flag).run()
            ref=svc.historical(pd.read_csv(svc.HOLD/"metrics.csv"),flag,None,scope)
            np.testing.assert_allclose(app.dataframe[0].value["全天 MAE"],ref.mae.round(4))
            assert len(app.dataframe[1].value)==6


def test_prediction_state(monkeypatch):
    app=start()
    go(app,4)
    assert app.info
    go(app,3)
    app.segmented_control(key="view").set_value("次日预测").run()
    click(app,"生成次日预测")
    assert app.session_state["fits"]==1
    go(app,4)
    with monkeypatch.context() as patch:
        patch.setattr(svc,"predict_day",lambda *args: pytest.fail("份量变化不应训练"))
        app.slider[0].set_value(1.30).run()
        assert not app.exception
        assert app.session_state["fits"]==1
    go(app,3)
    app.segmented_control(key="model").set_value("B").run()
    assert "prediction" not in app.session_state
    click(app,"生成次日预测")
    app.segmented_control(key="kind").set_value("考试日").run()
    assert "prediction" not in app.session_state
    click(app,"生成次日预测")
    go(app,1)
    app.segmented_control[0].set_value("正常样例").run()
    click(app,"载入本次会话")
    assert "prediction" not in app.session_state and app.session_state["source"]==svc.TEMP
    go(app,3)
    click(app,"生成次日预测")
    assert app.session_state["prediction"][1].日期.eq("2025-09-21").all()
    app.selectbox(key="source").select(svc.BUILTIN).run()
    assert "prediction" not in app.session_state
    go(app,4)
    assert app.info


def test_range():
    app=start()
    go(app,2)
    app.date_input[0].set_value((pd.Timestamp("2025-09-01").date(),)*2).run()
    assert not app.exception and len(app.get("plotly_chart"))==5



@pytest.mark.parametrize("manifest,count",[("formal/freeze.sha256",25),("experiments/experiment.sha256",49)])
def test_published_checksums(manifest,count):
    from hashlib import sha256
    lines=(svc.V2/manifest).read_text().splitlines()
    assert len(lines)==count
    for line in lines:
        expected,name=line.split("  ")
        path=ROOT/name
        raw=path.read_bytes()
        if path.suffix!=".csv":
            raw=raw.replace(b"\r\n",b"\n")
        assert sha256(raw).hexdigest()==expected,name


def test_v1_entry_and_v2_template_zero():
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
    assert not app.exception
    f,c=svc.pair()
    f["passenger_count"]=0
    pred=svc.forecast(f,c,"普通日期")
    plan,summary,spans=meal_plan(pred)
    assert not spans and plan.建议份数.sum()==0
    assert summary.高峰区间.eq("无客流高峰").all()
