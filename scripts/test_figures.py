"""根据冻结实验输出生成可缩放的论文插图与案例表。"""
import pandas as pd

from scripts.run_test import OUT, save
from src.evaluation import MEALS, metrics

CASES = {
    "2025-12-16": ("首个普通教学日", "上周同期处于模拟考试期，历史峰位差异可能削弱基线。"),
    "2025-12-18": ("滚动C全天MAE第二高，模拟活动日", "活动标记只区分有无活动，可能不足以刻画具体峰值强度。"),
    "2025-12-21": ("滚动C相对A的全天MAE劣化最大", "相邻两个周日的客流可能较相似，使上周同期更有优势。"),
    "2025-12-22": ("模拟考试首日，滚动C全天MAE最高", "前一天是周末，历史均值可能跟不上考试首日峰位与幅度的变化。"),
}
MODES = {"rolling": "逐日滚动", "fixed": "固定模型"}
COLORS = ["#182536", "#b45217", "#305dba", "#008375"]


def label(x, y, text, anchor="start", size=18, color="#182536"):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{text}</text>'


def figure(path, title, body):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="560" viewBox="0 0 1080 560" '
           'font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><rect width="1080" height="560" fill="white"/>'
           + label(36, 45, title, size=26) + body + '</svg>')
    path.write_text(svg, encoding="utf-8")


def curves(folder, date, g, title):
    body = label(32, 92, "人次 / 半小时")
    for n in range(0, 601, 100):
        y = 493 - n * .62
        body += label(72, y+6, n, "end") + f'<path d="M84 {y}H1024" stroke="#d4dce5"/>'
    for slot in range(0, 48, 4):
        body += label(84+slot*20, 527, f"{slot//2:02d}:00", "middle")
    for i, key in enumerate(["passenger_count", "A", "B", "C"]):
        pts = " ".join(f"{84+j*20},{493-v*.62:.2f}" for j, v in enumerate(g[key]))
        x = 250+i*200
        dash = ["none", "9 6", "3 4", "14 4 3 4"][i]
        body += (f'<g fill="none" stroke="{COLORS[i]}" stroke-width="3" stroke-dasharray="{dash}">'
                 f'<polyline points="{pts}"/><path d="M{x} 86h44"/></g>')
        body += label(x+54, 92, ["模拟实际值", "A 上周同期", "B 基础树", "C 校历树"][i])
    figure(folder / f"{date}.svg", f"{date}  ·  {title}  ·  {MODES[folder.parent.name]}", body)


def cases(mode):
    folder = OUT / mode / "cases"
    folder.mkdir(exist_ok=True)
    df = pd.read_csv(folder.parent / "predictions.csv")
    df = df[df.date.isin(CASES)].copy()
    for s in "ABC":
        df[s+"_error"] = df[s] - df.passenger_count
    save(folder, "curves", df)
    peaks, report = [], [f"# {MODES[mode]} · 模拟独立测试案例",
        "两种模式使用相同案例，按滚动主实验选日。误差为预测减实际。推测未经因果验证。"]
    for d, g in df.groupby("date"):
        reason, possible = CASES[d]
        curves(folder, d, g, reason)
        worst = g.loc[g.C_error.abs().idxmax()]
        report += [f"## {d} · {reason}", f"![客流曲线]({d}.svg)",
                   "观察到 A、B、C 的全天 MAE 分别为 " + "、".join(f"{metrics(g,s)['mae']:.2f}" for s in "ABC") +
                   f" 人次。C 最大绝对误差出现在 {worst.datetime[11:16]}，模拟实际 {worst.passenger_count}，预测 {worst.C}，有符号误差 {worst.C_error:+d} 人次。",
                   "可能原因：" + possible, "|餐次|实际|A|B|C|\n|---|---|---|---|---|"]
        for meal, (a,b) in MEALS.items():
            sample = g[g.time_slot.between(a,b-1)]
            times = {s: sample.loc[sample[s].idxmax(), "datetime"][11:16] for s in ["passenger_count","A","B","C"]}
            peaks.append(dict(date=d, meal=meal, actual=times.pop("passenger_count"), **times))
            report[-1] += "\n|" + "|".join([meal, peaks[-1]["actual"], *times.values()]) + "|"
    save(folder, "peaks", pd.DataFrame(peaks))
    (folder / "分析.md").write_text("\n\n".join(report), encoding="utf-8")


def main():
    for mode in MODES:
        cases(mode)
    scores = pd.concat([pd.read_csv(OUT / m / "metrics.csv").assign(mode=m) for m in MODES])
    save(OUT, "comparison", scores)
    for scope, title in [("all","全部14天"), ("exam","考试7天")]:
        body = label(40, 89, "人次 / 半小时     ·     同一尺度，越低越好")
        for j, (key, name) in enumerate([("mae","全天 MAE"), ("open_mae","营业 MAE"), ("peak_mae","高峰 MAE")]):
            x = 160 + j*305
            body += label(x, 138, name, size=21)
            for i, row in enumerate(scores[scores.scope == scope].to_dict("records")):
                y = 170 + i*58 + (i//3)*20
                w = row[key]*2.7
                color = COLORS[" ABC".index(row["scheme"])]
                if j == 0:
                    body += label(143, y+21, MODES[row["mode"]]+" "+row["scheme"], "end")
                body += f'<rect x="{x}" y="{y}" width="{w}" height="28" fill="{color}"/>'
                body += label(x+w+6, y+21, f"{row[key]:.2f}")
        figure(OUT / f"{scope}.svg", f"模拟独立测试  ·  {title}  ·  客流预测绝对误差", body)


if __name__ == "__main__":
    main()
