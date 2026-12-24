import pytest
from streamlit.testing.v1 import AppTest
from config import ROOT
from src.meal_plan import meal_plan
from src.dashboard import read_pair
import pandas as pd


def sample():
    return pd.DataFrame({"日期":"2025-12-30", "时间":pd.date_range("2025-12-30",periods=48,
        freq="30min").strftime("%H:%M"),"模拟校历":"普通日期","来源":"模拟","预测人次":0})


@pytest.mark.parametrize("slots", [[],[0,11],[44,47],[12,43]])
def test_closed_warning(slots):
    f = sample()
    f.loc[slots,"预测人次"] = 5
    plan,summary,_ = meal_plan(f)
    closed = [s for s in slots if s<12 or s>=44]
    assert plan.attrs["closed_nonzero"] == f.loc[closed,"时间"].tolist()
    assert plan.loc[closed,"建议份数"].sum()==0
    assert summary.建议份数.sum()==5*(len(slots)-len(closed))


def test_visible_warning():
    t = AppTest.from_file(str(ROOT/"app.py"),default_timeout=20).run()
    f = sample()
    f.loc[44,"预测人次"]=9
    t.session_state["last_result"]=(*read_pair(),"普通日期",f)
    t.session_state["scenario"]="普通日期"
    t.sidebar.radio[0].set_value("备餐辅助").run()
    assert not t.exception and "22:00" in t.warning[0].value
    assert t.metric[0].value=="0 份"
