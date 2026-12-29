import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from v2.formal.build import ROOT, P, SEEDS, build, check, paired
from v2.formal.charts import render

DATA = ROOT / "frozen"


def test_manifest():
    paths = set()
    for line in (ROOT/"freeze.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        f = ROOT.parents[1]/name
        b = f.read_bytes()
        if f.suffix in {".py", ".md"}:
            b = b.replace(b"\r\n", b"\n")
        assert hashlib.sha256(b).hexdigest() == expected, name
        paths.add(f)
    assert set(DATA.iterdir()) <= paths


def test_rebuild(tmp_path):
    folder = tmp_path/"v2"
    ref = json.loads((DATA/"zhaw.json").read_text())
    build(folder, ref)
    assert set(p.name for p in folder.iterdir()) == set(p.name for p in DATA.iterdir())
    for f in DATA.iterdir():
        if f.name == "generation.json":
            assert json.loads(f.read_text())["runs"] == json.loads((folder/f.name).read_text())["runs"]
        else:
            assert f.read_bytes() == (folder/f.name).read_bytes()
    with pytest.raises(FileExistsError):
        build(folder, ref)


@pytest.mark.parametrize("seed", SEEDS)
def test_pair_and_compatibility(seed):
    cal = pd.read_csv(DATA/"calendar.csv")
    on, off = (pd.read_csv(DATA/f"{seed}_{mode}.csv") for mode in ("on", "off"))
    for df in (on, off):
        check(df, cal)
        assert df.shape == (5760, 6)
    assert len(cal) == 120
    assert cal.date.iloc[[0, 91, 105, 119]].tolist() == [
        "2025-09-01","2025-12-01","2025-12-15","2025-12-29"]
    pd.testing.assert_frame_equal(paired(off, cal), on)
    factors = cal.day_type.map(P["factor_percent"]).fillna(100).to_numpy()
    a, b = [x.passenger_count.to_numpy().reshape(-1, 48) for x in (off, on)]
    assert (a == b).all(axis=1).sum() == 89
    assert (a[factors == 100] == b[factors == 100]).all()
    assert np.all(np.abs(b - a*factors[:, None]/100) < 1)
    assert np.array_equal(b.sum(1), (a.sum(1)*factors+50)//100)


def test_meal_share_and_lunch():
    f = pd.read_csv(DATA/"42_on.csv")
    c = pd.read_csv(DATA/"comparison.csv").iloc[0]
    n = f.groupby("time_slot").passenger_count.sum().to_numpy()
    counts = np.array([sum(n[12:18]),sum(n[22:26]),sum(n[34:40])])
    assert sum(counts) == 262981 - 11937
    for k, v, ref in zip(["breakfast","lunch","dinner"], counts, [20594,22824,16448]):
        assert c[k+"_pp"] == pytest.approx(100*(v/counts.sum()-ref/59866))
    a = np.array([2,8,1454,5188,4504,1887,448,40,2,4])/13537
    weekday = pd.to_datetime(f.date).dt.day_of_week < 5
    b = f[weekday].groupby("time_slot").passenger_count.sum().to_numpy()[20:30]
    assert c.lunch_TV == pytest.approx(abs(a-b/b.sum()).sum()/2)
    assert (c.zhaw_peak, c.sample_peak, c.zhaw_width, c.sample_width) == (690,720,60,60)
    assert (ROOT/"comparison.svg").read_text(encoding="utf8") == render()
