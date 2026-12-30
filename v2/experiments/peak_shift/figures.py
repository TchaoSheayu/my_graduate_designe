"""Rebuild the supplemental figures and case tables only in a new directory."""
import argparse
from pathlib import Path
import pandas as pd

from v2.experiments import figures as v1plot
from .run import RESULTS, CFG, LO, HI, save

NAMES = ["S0 原始","S1 提前","S2 推迟"]
COLORS = v1plot.COLORS


def choose(pred):
    lunch = pred[(pred.seed==CFG["case_seed"]) & (pred.scenario!="S0") &
                 (pred.is_exam_week==1) & pred.time_slot.between(LO,HI-1)].copy()
    # Integer sums avoid deciding ties by binary rounding.
    lunch["gain"] = abs(lunch.B-lunch.passenger_count)-abs(lunch.C-lunch.passenger_count)
    pool = lunch.groupby(["date","scenario"]).gain.sum().reset_index()
    mid = pool.gain.median()
    selected = []
    for rule in ["最大","最小","中位附近"]:
        if rule=="中位附近":
            if len({s for _,s,_ in selected})==1:
                pool = pool[pool.scenario!=selected[0][1]]
            pool = pool.assign(distance=(pool.gain-mid).abs())
        key = "distance" if rule=="中位附近" else "gain"
        pick = pool.sort_values([key,"date","scenario"],ascending=[rule!="最大",True,True]).iloc[0]
        selected.append((pick.date,pick.scenario,rule))
        pool = pool[pool.date!=pick.date]
    return selected


def draw(folder):
    pred = pd.read_csv(folder/"predictions.csv")
    means = pd.read_csv(folder/"summary.csv").query("scope=='exam'")
    gains = pd.read_csv(folder/"gains.csv").query("scope=='exam' and contrast=='B-C'")
    lunch = pred[pred.time_slot.between(LO,HI-1) & pred.is_exam_week.eq(1)]
    avg = lunch.groupby(["time_slot","scenario"]).passenger_count.mean().unstack()
    save(folder,"profile",avg.reset_index())
    labels = [f"{i//2}:{30*(i%2):02}" for i in range(LO,HI)]
    v1plot.plot("profile","考试日期午餐分布","每种情景 5 个种子 × 7 天，按半小时取均值",
                labels,[(name,avg[name[:2]],col) for name,col in zip(NAMES,COLORS)],50,"模拟人次")
    for metric, title, unit, step in [("lunch","午餐峰时绝对误差","分钟",5),
                                      ("lunch_mae","午餐人数 MAE","人次 / 半小时",10)]:
        grid = means[means.metric==metric].pivot(index="scenario",columns="scheme",values="mean")
        v1plot.plot(metric,"考试日期"+title,"五种子等权平均 · 误差越小越好",NAMES,
                    [(model,grid[model],col) for model,col in zip("ABC",COLORS)],step,unit,True)
        diff = gains.pivot(index="seed",columns="scenario",values=metric)
        v1plot.plot(metric+"_seeds","考试日期"+title+"的改善量",
                    "横轴为种子 · B 减 C，正值代表 C 误差更低",diff.index,
                    [(name,diff[name[:2]],col) for name,col in zip(NAMES,COLORS)],
                    2 if metric=="lunch" else .4,unit,True)
    cases,details = [],[]
    for day,scenario,rule in choose(pred):
        group = lunch[(lunch.date==day)&(lunch.seed==CFG["case_seed"])]
        f = group[group.scenario==scenario].reset_index(drop=True)
        f["S0"] = group[group.scenario=="S0"].passenger_count.to_numpy()
        cases.append(f)
        for key in ["S0","passenger_count","A","B","C"]:
            top = f[key].idxmax()
            details.append(dict(date=day,scenario=scenario,selection=rule,series=key,
                peak=f.datetime[top][11:16],height=f[key][top],
                minutes=abs(top-f.passenger_count.idxmax())*30,
                lunch_mae=abs(f[key]-f.passenger_count).mean()))
        v1plot.plot(day,f"{day} · {scenario} 午餐分时预测",
                    f"种子 42 · B 相对 C 的误差差值（B−C）{rule} · 实际值为平移后的模拟客流",
                    labels,[("模拟实际",f.passenger_count,v1plot.DARK)]+
                    [(s,f[s],col) for s,col in zip("ABC",COLORS)],100,"模拟人次")
    save(folder,"cases",details)
    save(folder,"case_curves",pd.concat(cases))


def main(folder):
    target = folder/"figures"
    target.mkdir(exist_ok=False)
    previous = v1plot.FIG
    try:
        v1plot.FIG = target
        draw(folder)
    finally:
        v1plot.FIG = previous


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=RESULTS)
    main(parser.parse_args().out)
