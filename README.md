# 校园食堂分时客流预测系统 · 第一阶段
全部记录均为模拟。已有数据生成、校验、统计和测试，尚未开发预测、界面和备餐。见 [V1.1](docs/总体设计方案_V1.1.md) 和 [测试报告](docs/第一阶段测试报告.md)。

## Windows PowerShell
在项目目录执行。已有 .venv 时跳过第一行，已安装依赖时跳过第二行。实测 Python 3.13.16。直接调用虚拟环境中的解释器，无须激活。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.generate_data
.\.venv\Scripts\python.exe -m pytest -q --junitxml=results/tests.xml
```

生成命令会覆盖同名模拟文件及统计和配置快照，请先备份改动。config.py 保存参数，src/simulator.py 生成校历和人数，src/validator.py 返回错误列表，空列表表示通过，src/analysis.py 统计分组及峰值。scripts/generate_data.py 依次调用它们。tests/test_phase1.py 既测试函数也检查落盘文件。正式实验前锁定参数和数据版本。

- data/raw 为完整客流和校历，data/samples 中三个样例分别搭配同目录 calendar.csv。
- results/statistics 为统计汇总和逐日峰值，results/configs 为参数及原始 CSV 的 SHA-256 摘要。
- docs 包含[需求](docs/需求分析.md)、[字段](docs/数据字典.md)、[规则](docs/数据仿真规则.md)、[来源](docs/数据来源说明.md)。
