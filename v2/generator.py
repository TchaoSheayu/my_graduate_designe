"""仅生成内存样例，参数为独立假设，不代表真实食堂。"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.simulator import calendar

WINDOWS = ((12, 20), (20, 30), (30, 44))


@dataclass(frozen=True)
class Profile:
    mean: float
    shares: tuple
    centers: tuple  # 当地零点起分钟
    widths: tuple   # 高斯标准差（分钟）
    sigma: float = .12
    concentration: float = 80
    jitter: float = 12
    # 可选餐内相对权重（8、10、14槽），只接受完整、已核实的形状。
    curves: tuple | None = None


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    weekday: Profile = Profile(2400, (.25, .45, .30), (450, 720, 1080), (35, 45, 50))
    weekend: Profile = Profile(1800, (.20, .40, .40), (510, 750, 1110), (45, 50, 55))
    # 只有显式选择假设情景时才启用。默认无校历效应。
    effects: bool = False
    factors: tuple = (1., 1., 1.)  # 考试、放假、活动


def check(p):
    if p.curves is not None:
        if len(p.curves) != 3:
            raise ValueError("需要三条餐内曲线")
        for weights, (lo, hi) in zip(p.curves, WINDOWS):
            a = np.asarray(weights, dtype=float)
            if (a.shape != (hi-lo,) or not np.isfinite(a).all() or (a < 0).any()
                    or not 0 < a.sum() < np.inf):
                raise ValueError("餐内曲线缺失或权重非法")
    for field in (p.shares, p.centers, p.widths):
        if np.shape(field) != (3,) or not np.isfinite(field).all():
            raise ValueError("每餐需要一个有限参数")
    if (min(p.shares) <= 0 or not np.isclose(sum(p.shares), 1)
            or min(p.widths) < 1):
        raise ValueError("三餐权重必须为正且和为1，宽度至少1分钟")
    if not (0 < p.mean <= 1e7 and 0 <= p.sigma <= 1
            and 1 <= p.concentration <= 1e6 and 0 <= p.jitter <= 60):
        raise ValueError("日型参数超出样例工具范围")
    for (lo, hi), center in zip(WINDOWS, p.centers):
        if not lo * 30 <= center < hi * 30:
            raise ValueError("峰位必须在对应餐窗内")


def generate_flow(cal, settings=Settings()):
    if not cal.equals(calendar()):
        raise ValueError("需要完整的 V1 模拟校历")
    for p in (settings.weekday, settings.weekend):
        check(p)
    if (np.shape(settings.factors) != (3,) or not np.isfinite(settings.factors).all()
            or any(abs(f - 1) > .050001 for f in settings.factors)):
        raise ValueError("假设系数限 0.95 至 1.05")
    counts = np.zeros((len(cal), 48), dtype=int)
    for i, day in enumerate(cal.itertuples()):
        # 按日期隔离随机序列，情景变动不会扰动后续普通日期。
        rng = np.random.default_rng([settings.seed, i])
        p = settings.weekend if day.is_weekend else settings.weekday
        factor = 1.
        if settings.effects:
            for flag, value in zip((day.is_exam_week, day.is_holiday, day.is_event_day),
                                   settings.factors):
                if flag:
                    factor = value
                    break
        scale = rng.lognormal(-p.sigma ** 2 / 2, p.sigma)
        total = round(p.mean * scale * factor)
        weights = rng.dirichlet(np.array(p.shares) * p.concentration)
        offsets = rng.uniform(-p.jitter, p.jitter, 3)
        meals = rng.multinomial(total, weights)
        for k, (lo, hi) in enumerate(WINDOWS):
            if p.curves is None:
                distance = np.arange(lo, hi) * 30 - p.centers[k] - offsets[k]
                log_mass = -.5 * (distance / p.widths[k]) ** 2
                mass = np.exp(log_mass - log_mass.max())
            else:
                # 将分数槽位移按比例分给左右邻槽，越界权重收回到餐窗边缘。
                positions = np.clip(np.arange(hi-lo) + offsets[k]/30, 0, hi-lo-1)
                left = positions.astype(int)
                fraction = positions-left
                weights = np.asarray(p.curves[k], dtype=float)
                mass = np.zeros(hi-lo)
                np.add.at(mass, left, weights * (1-fraction))
                np.add.at(mass, np.minimum(left+1, hi-lo-1), weights * fraction)
            counts[i, lo:hi] = rng.multinomial(meals[k], mass / mass.sum())

    times = pd.date_range(cal.date.iloc[0], periods=counts.size, freq="30min")
    return pd.DataFrame({"datetime": times.strftime("%Y-%m-%d %H:%M:%S"),
                         "date": times.strftime("%Y-%m-%d"),
                         "time_slot": np.tile(np.arange(48), len(cal)),
                         "time": times.strftime("%H:%M"),
                         "passenger_count": counts.ravel(), "data_source": "模拟"})
