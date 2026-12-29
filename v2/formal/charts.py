"""可编辑矢量图，数据只来自本阶段冻结表。"""
from .build import ROOT, SHARES, MEALS
import pandas as pd


def render():
    data = ROOT / "frozen"
    c = pd.read_csv(data/"comparison.csv")
    row = c.query("seed==42 and mode=='on'").iloc[0]
    colors = ["#176b68", "#b4542e"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="910" viewBox="0 0 1200 910">',
           '<rect width="1200" height="910" fill="white"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#193349">']

    def label(x, y, value, size=17, align="start", fill="#193349"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{fill}" font-size="{size}">{value}</text>')

    def line(x, y, x2, y2, color="#dfe7ed", width=1):
        svg.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    label(54, 52, "模拟客流与公开统计对照", 31)
    label(1140, 50, "V2.0   /   主种子 42   /   有校历影响", 17, "end")
    line(55, 75, 1140, 75)
    label(55, 115, "01   三餐构成 · 论文表 1 窗口", 21)
    label(600, 115, "02   五种子稳定性 · 营业日均模拟人次", 21)
    label(55, 153, "论文第五食堂", 16, fill=colors[0])
    label(230, 153, "模拟主样本", 16, fill=colors[1])
    for j, meal in enumerate(MEALS):
        y = 205 + j*74
        label(55, y+6, "早午晚"[j]+"餐")
        for k, v in enumerate([SHARES[j], row[meal+"_paper_window"]]):
            end = 120+v*800
            line(120, y-12+k*25, end, y-12+k*25, colors[k], 15)
            label(end+10, y-6+k*25, f"{v:.2%}", 15)
    stats = pd.read_csv(data/"statistics.csv")
    for j, name in enumerate(["种子","有影响","无影响","午餐 TV（有）"]):
        label(640+j*135, 156, name, 16, "middle")
    for i, item in enumerate(c[c["mode"]=="on"].itertuples()):
        means = stats[stats.seed==item.seed].set_index("mode").all_mean
        y = 200+i*43
        line(590, y+13, 1140, y+13)
        for j, v in enumerate([item.seed, f"{means['on']:.2f}", f"{means['off']:.2f}", f"{item.lunch_TV:.4f}"]):
            label(640+j*135, y, v, 17, "middle")
    label(55, 447, "03   午餐分布 · 各自十槽归一化", 21)
    label(55, 484, "ZHAW Grüental 单店交易", 17, fill=colors[0])
    label(350, 484, "模拟周一至五人次", 17, fill=colors[1])
    label(1140, 484, f"TV = {row.lunch_TV:.4f}    两者连续八成峰宽均为 60 分钟", 16, "end")
    for tick in range(0, 41, 10):
        y = 770-tick*6
        label(88, y+6, str(tick)+"%", 16, "end")
        line(100, y, 1140, y)
    for i in range(20, 30):
        x = 140+(i-20)*106
        label(x, 802, f"{i//2}:{i%2*30:02}", 15, "middle")
        for j, k in enumerate(["zhaw","sample"]):
            pos = x-16+j*32
            line(pos, 770, pos, 770-row[f"{k}_{i}"]*600, colors[j], 25)
    label(55, 850, "横轴为半小时起点。瑞士数据沿用文件钟面，未核实当地时区。模拟人次与交易分别归一化，不表示等量。", 16)
    label(55, 881, "改绘自 Meng 等（2025）表 2 与 Egeler（2020）Grüental 汇总，均为 CC BY 4.0。详见生成协议。", 15)
    return "\n".join(svg+["</g></svg>"])


if __name__ == "__main__":
    (ROOT/"comparison.svg").write_text(render(), encoding="utf8", newline="\n")
