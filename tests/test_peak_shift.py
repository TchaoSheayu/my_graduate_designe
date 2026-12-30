from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from v2.experiments.peak_shift import run as r


def read(name):
    return pd.read_csv(r.RESULTS/f"{name}.csv")


def test_freeze():
    r.verify_inputs()
    lines = (r.BASE/"results.sha256").read_text().splitlines()
    assert len(lines)==24
    for line in lines:
        digest,path = line.split("  ")
        data = (r.BASE/path).read_bytes()
        if not path.endswith(".csv"):
            data = data.replace(b"\r\n",b"\n")
        assert sha256(data).hexdigest()==digest


def test_boundaries():
    x = [5,4,0,0,0,8,0,0,2,3]
    for step,expected,n in [(-1,[9,0,0,0,8,0,0,2,3,0],5),(1,[0,5,4,0,0,0,8,0,0,5],3)]:
        y,k = r.move(x,step)
        assert y.tolist()==expected and k==n
    with pytest.raises(ValueError):
        r.move([-1]*10,1)


@pytest.mark.parametrize("seed",r.CFG["seeds"])
def test_shift_series(seed):
    source = pd.read_csv(r.FROZEN/f"{seed}_on.csv")
    cal = pd.read_csv(r.FROZEN/"calendar.csv")
    exam = cal.is_exam_week.to_numpy()==1
    before = source.passenger_count.to_numpy().reshape(-1,48)
    predictions = read("predictions")
    for scenario,step in r.CFG["shift_slots"].items():
        flow,audit = r.shift(source,cal,step)
        pd.testing.assert_frame_equal(flow,r.shift(source,cal,step)[0])
        assert not r.validate(flow,cal)
        actual = flow.passenger_count.to_numpy().reshape(-1,48)
        assert (actual>=0).all() and actual.dtype.kind in "iu"
        assert not actual[:,np.r_[0:12,44:48]].any()
        assert np.array_equal(actual[~exam],before[~exam])
        expected = before.copy()
        expected[exam,20:30] = 0
        for i in range(20,30):
            expected[exam,max(20,min(29,i+step))] += before[exam,i]
        assert np.array_equal(expected,actual)
        for lo,hi in [(0,48),(12,20),(20,30),(30,44)]:
            assert np.array_equal(actual[:,lo:hi].sum(1),before[:,lo:hi].sum(1))
        assert len(audit)==19 and (audit.actual_minutes==30*step).all()
        data = r.build_dataset(flow,cal)
        assert len(r.inputs(flow,cal,data))==14  # independently rebuilt from strictly earlier flow
        sub = predictions[(predictions.seed==seed)&(predictions.scenario==scenario)]
        assert sub.datetime.tolist()==flow.datetime.tail(672).tolist()
        assert np.array_equal(sub.passenger_count,actual[-14:].ravel())
        assert np.array_equal(sub.A,actual[-21:-7].ravel())
        assert np.array_equal(sub.train_n,np.repeat(4416+48*np.arange(14),48))
        assert (pd.to_datetime(sub.date)-pd.to_datetime(sub.train_end)==pd.Timedelta(days=1)).all()
        assert sub.history_end.equals(sub.train_end)


def test_recalculate():
    groups = read("predictions").groupby(["seed","scenario"])
    metrics = read("metrics")
    assert len(metrics)==90 and len(groups)==15
    for row in metrics.itertuples():
        f = groups.get_group((row.seed,row.scenario))
        if row.scope=="exam":
            f = f[f.is_exam_week==1]
        y = f.passenger_count.to_numpy().reshape(-1,48)
        p = f[row.scheme].to_numpy().reshape(-1,48)
        d = p-y
        peak = d[:,np.r_[14:18,22:26,34:38]]
        t = np.abs(y[:,20:30].argmax(1)-p[:,20:30].argmax(1))*30
        assert row.n==len(f)
        np.testing.assert_allclose([getattr(row,name) for name in r.CFG["metrics"]],
            [abs(d).mean(),abs(d[:,12:44]).mean(),abs(peak).mean(),peak.mean(),
             abs(d[:,20:30]).mean(),t.mean(),d[:,20:30].mean()])


def test_shift_view():
    app = AppTest.from_file(str(r.ROOT/"v2/app_v2.py"),default_timeout=30).run()
    app.button(key="nav3").click().run()
    app.segmented_control(key="view").set_value("实验评估").run()
    app.toggle(key="shift_view").set_value(True).run()
    fields = r.CFG["metrics"][:-1]
    for key,label in [("exam","考试日期"),("all","全部测试日")]:
        app.segmented_control[1].set_value(label).run()
        assert not app.exception
        df = read("metrics")
        expected = df[df.scope==key].groupby(["scenario","scheme"])[fields].mean()
        np.testing.assert_allclose(app.dataframe[0].value.iloc[:,2:],expected.round(4))
