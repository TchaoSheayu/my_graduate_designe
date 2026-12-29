"""Render SVG from frozen experiment records without model calls."""
from math import ceil, floor

import pandas as pd

from .run import OUT, FROZEN, save
from src.evaluation import MEALS

FIG = OUT/"figures"
COLORS = ["#b65b22", "#2860af", "#008473"]
DARK = "#1a2a40"


def plot(name, title, subtitle, labels, series, step, unit, bars=False):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="560" viewBox="0 0 1100 560">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Microsoft YaHei, sans-serif">']

    def text(x, y, s, size=16, color=DARK, align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{align}">{s}</text>')

    def line(a,b,c,d,color,w=1):
        svg.append(f'<path d="M{a} {b} L{c} {d}" stroke="{color}" stroke-width="{w}"/>')

    text(48,42,title,26)
    text(48,75,subtitle,16)
    text(48,119,unit,15)
    vals = [v for _,values,_ in series for v in values]
    high = max(0,ceil(max(vals)/step))
    low = min(0,floor(min(vals)/step))
    if low == high:
        high += 1
    def y(v):
        return round(454-300*(v/step-low)/(high-low),2)

    for i in range(low,high+1):
        level = y(i*step)
        text(82,level+5,f"{i*step:g}",14,align="end")
        line(92,level,1050,level,"#a1b1c0" if i==0 else "#e0e8ed")
    gap = 946/len(labels)
    centers = [98+gap*(i+.5) for i in range(len(labels))]
    for x, s in zip(centers, labels):
        text(x,486,s,14,align="middle")
    for j,(key, values, color) in enumerate(series):
        pos = 340+j*180
        line(pos,113,pos+30,113,color,4)
        text(pos+40,119,key,16)
        if bars:
            width = min(56, gap*.8/len(series))
            for x,v in zip(centers,values):
                xx = x+(j-(len(series)-1)/2)*width
                line(xx,y(0),xx,y(v),color,width*.8)
                text(xx,y(v)+(-8 if v>=0 else 18),f"{v:.4f}" if step<1 else f"{v:.2f}",13,color,"middle")
        else:
            points = " ".join(f"{x:.2f},{y(v)}" for x,v in zip(centers,values))
            dash = 'stroke-dasharray="7 4"' if key=="B" else ""
            svg.append(f'<polyline points="{points}" stroke="{color}" {dash} stroke-width="2.6" fill="none"/>')
            if len(labels)<20:
                for x,v in zip(centers,values):
                    svg.append(f'<circle cx="{x}" cy="{y(v)}" r="3.3" fill="{color}"/>')
    text(48,536,"V2.0   /   公开统计参考的合成数据     ·     2025 年 12 月 16–29 日     ·     逐日滚动",15,"#506581")
    (FIG/(name+".svg")).write_text("\n".join(svg+["</g></svg>"]),encoding="utf8",newline="\n")


def primary(table):
    return table[(table.seed==42)&(table.scenario=="on")&(table["mode"]=="rolling")]


def cases(pred, daily):
    cal = pd.read_csv(FROZEN/"calendar.csv").set_index("date")
    c = daily[daily.scheme=="C"].set_index("date").sort_index()
    days = cal.loc[c.index]
    chosen = [days[days.day_type==kind].index[0] for kind in ["教学日","考试"]]
    for asc in (False,True):
        chosen.append(c.drop(chosen).mae.sort_values(ascending=asc,kind="stable").index[0])
    peaks = []
    for date,reason in zip(chosen,["首个普通教学日","考试首日","C 全天误差最高","C 全天误差最低"]):
        part = pred[pred.date==date].sort_values("time_slot")
        labels = [f"{i//2:02}:00" if i%4==0 else "" for i in range(48)]
        series = [("模拟实际",part.passenger_count,DARK)]
        series += [(s,part[s],col) for s,col in zip("ABC",COLORS)]
        plot(date, date+"   "+reason,"种子 42 · 有影响   /   横轴为半小时起点，B、C 曲线多处重叠",
             labels,series,100,"模拟人次")
        for meal,(lo,hi) in MEALS.items():
            row = dict(date=date, reason=reason, meal=meal)
            for key,values,_ in series:
                top = part.loc[values.iloc[lo:hi].idxmax()]
                row[key] = top.datetime[11:16]
            peaks.append(row)
    save(OUT,"case_peaks",peaks)
    save(OUT,"case_curves",pred[pred.date.isin(chosen)])
    save(OUT,"case_errors",daily[daily.date.isin(chosen)])


def main():
    FIG.mkdir(exist_ok=True)
    def read(name):
        return pd.read_csv(OUT/(name+".csv"))
    daily = primary(read("daily"))
    cases(primary(read("predictions")),daily)
    metrics = primary(read("metrics"))
    all_days = metrics[metrics.scope=="all"].set_index("scheme")
    plot("errors","三种方案的平均绝对误差","种子 42 · 有影响   /   越小越好",
         ["全天","营业","固定高峰"],[(s,all_days.loc[s,["mae","open_mae","peak_mae"]],col)
         for s,col in zip("ABC",COLORS)],10,"MAE（人次）",True)
    for key,title,unit,step in [("mae","每日全天误差","MAE（人次）",5),
                                 ("bias","每日高峰平均有符号偏差","偏差（人次）",20)]:
        df = daily.pivot(index="date",columns="scheme",values=key)
        plot("daily_"+key,title,"种子 42 · 有影响   /   22–28 日为模拟考试；偏差为预测减模拟实际",
             [d[-2:]+"日" for d in df.index],[(s,df[s],col) for s,col in zip("ABC",COLORS)],step,unit)
    frame = read("metrics").query("mode=='rolling' and scenario=='on' and scope=='all'")
    df = frame.pivot(index="seed",columns="scheme",values="mae")
    plot("seeds","五个数据种子下的全天误差","有影响   /   横轴为数据种子，模型随机种子统一为 42",
         df.index,[(s,df[s],col) for s,col in zip("ABC",COLORS)],3,"MAE（人次）",True)
    df = read("gains").query("mode=='rolling' and scope=='all' and contrast=='B-C'").pivot(
        index="seed",columns="scenario",values="mae")
    plot("paired","有无特殊校历影响时，加入校历特征的改善量","横轴为数据种子   /   正数表示 C 误差更低，负数表示 B 误差更低",
         df.index,[("有影响",df.on,COLORS[2]),("无影响",df.off,COLORS[0])],.03,"B − C 全天 MAE（人次）",True)


if __name__ == "__main__":
    main()
