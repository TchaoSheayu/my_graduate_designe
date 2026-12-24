# 校园食堂分时客流预测系统 · 第七阶段

[验收报告](docs/第七阶段开发与验收报告.md) · [第28题原文追踪](docs/需求追踪与验收清单.md) · [设计与接口](docs/系统设计与模块接口.md) · [独立部署与排错](docs/部署验证报告.md) · [功能测试](docs/功能测试报告.md) · [性能测试](docs/性能测试报告.md)

已验证 Windows 11 x64、Python 3.13.16。请使用完整仓库和独立虚拟环境，安装后用 `.\.venv\Scripts\python.exe -m pip check` 检查。若端口被占用，可同时修改启动参数和浏览器地址。缺文件时恢复仓库中的归档，不要重跑实验。下方历史阶段脚本仅供研究复现，部分命令会覆盖同名文件。

选择「智能预测 → 次日预测」生成48段预测，再打开「备餐辅助」。动态高峰和份数只供模拟参考。[第六阶段报告](docs/第六阶段开发报告.md) · [后续计划与验收清单](docs/需求追踪与验收清单.md)

本地中文演示，使用模拟数据。Windows PowerShell 在项目根目录执行。已有虚拟环境时跳过第一行，已有第五阶段依赖时直接执行最后一行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8518
```

打开 http://127.0.0.1:8518 ，按 Ctrl+C 停止。演示已有系统不需要重新生成数据、运行验证或独立测试。

### 目录说明

- app.py 负责五页导航、校历选项和预测状态，.streamlit/config.toml 管理主题和上传大小。
- src/meal_plan.py 计算峰值区间和分时段建议，ui/meals.py 展示备餐页，scripts/meal_ui_check.py 执行独立浏览器验收。
- ui/charts.py 统一图表、指标卡片及下载。src/dashboard.py 负责统计、校验、历史回放和调用已有模型，src 其余模块保留原算法。
- data/raw、data/samples、data/processed 存放模拟原始数据、异常演示样例、特征表。results/validation 和 results/test 存放冻结实验。
- scripts 存放实验脚本、benchmark.py、browser_timing.py 和可选的浏览器验收脚本，tests 存放七阶段自动化测试。
- results/performance 保存分次计时及环境，results/acceptance 保存安装、下载、截图和冻结核验。docs/diagrams 保存可编辑 SVG 及高清 PNG。
- docs 存放阶段报告、[系统操作说明](docs/系统操作说明.md)及 screenshots 真实截图。

全量回归运行 `.\.venv\Scripts\python.exe -m pytest -q -W error`。已有报告请保留，重新导出 XML 时换用新文件名。

## 第四阶段归档说明

已完成模拟独立测试。使用仓库中现有数据、特征和第三阶段冻结参数，不要重跑选参。首次安装可按下方归档说明创建虚拟环境并安装 requirements.txt。复现命令会覆盖同名第四阶段结果。

```powershell
.\.venv\Scripts\python.exe -m scripts.run_test
.\.venv\Scripts\python.exe -m scripts.test_figures
.\.venv\Scripts\python.exe -m pytest -q -W error --junitxml=results/phase4-tests.xml
```

[实验设计与分析](docs/实验设计.md) · [对比数据](results/test/comparison.csv) · [滚动案例](results/test/rolling/cases/分析.md) · [固定案例](results/test/fixed/cases/分析.md)

results/test 下的 rolling 与 fixed 各有 config.json、rounds.csv、predictions.csv、daily.csv、metrics.csv 及 cases 文件夹。SVG 可插入论文，all.svg 和 exam.svg 分别展示全期和考试期。cases 下 curves.csv 保存逐段有符号误差，peaks.csv 保存峰顶时刻。系统界面和备餐模块尚未开发。

## 第三阶段归档说明
本阶段完成 A/B/C 逐日滚动验证。原始数据和特征表已随仓库保存，直接使用现有文件。首次复现需在项目根目录使用 Python 3.13 创建 .venv（已有时跳过第一行）。以下 PowerShell 命令会覆盖同名第三阶段输出，复跑前请保留所需版本。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.run_validation
.\.venv\Scripts\python.exe -m pytest -q -W error --junitxml=results/phase3-tests.xml
```

参阅[实验设计与第三阶段结果](docs/实验设计.md)。results/validation/selected.json 为下一阶段冻结参数。验证脚本仅读取至12月15日，未运行独立测试实验。原有数据完整性单元测试会检查全期文件，不涉及独立测试期的模型拟合或评分。尚未实现界面及备餐。

## 第二阶段归档说明
已有第一阶段原始数据时，直接在项目根目录运行下列命令。**不要重新生成原始数据**。第一条命令校验摘要、构造特征并写入划分配置，第二条运行两阶段全部测试。

```powershell
.\.venv\Scripts\python.exe -m scripts.build_features
.\.venv\Scripts\python.exe -m pytest -q -W error --junitxml=results/phase2-tests.xml
```

详见[第二阶段说明与测试报告](docs/第二阶段开发与测试报告.md)。

## 第一阶段归档说明（仅从零复现时使用）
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
