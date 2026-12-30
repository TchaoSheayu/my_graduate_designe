# 膳时运营台 V2.0｜第 7.4 阶段运行说明

## 本地启动

在仓库根目录、v2/public-data-feasibility 分支运行。测试环境为 Windows 11、Python 3.13.16。已有 .venv 可跳过前两行。建议使用项目锁定版本。

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run v2/app_v2.py --server.address=127.0.0.1 --server.port=8574
~~~

浏览器打开 http://127.0.0.1:8574 。停止时按 Ctrl+C。使用 python -m 让项目根目录参与模块查找。若端口被占用，同时更改命令和网址中的端口。若提示冻结摘要不符，先比对 a2bed91 与 ed9dfed，勿改摘要绕过检查。V2 使用 [独立主题](../.streamlit/config.toml)，V1 仍可通过 python -m streamlit run app.py 启动。

## 操作与数据口径

1. **首页仪表盘**固定查看 42_on 和独立测试期的滚动误差。点击 Plotly 图例隐藏或恢复系列，悬停查看数值。所有人数都是模拟客流。
2. **数据管理**下载正式客流明细与校历作为模板。两个 UTF-8 CSV 各不超过 5 MB。保留列、日期顺序、模拟标识和校历值，按 2025-09-01 至 12-29 范围内连续完整日期截取，每天 48 行。正式数据严格校验。上传只支持同一模拟模板，不能直接接入其他学校的流水。请选择去除个人信息的文件。选择上传后先预览，检查通过后点“载入本次会话”才生效。侧栏可切换来源；在数据管理的正式数据页可清空临时数据。刷新或关闭会话不持久保存。
3. **客流分析**默认取当前来源全部日期，日期框依次选起止日。星期与热力图按同组均值显示，饼图按三餐累计量计算。周末和考试标签可能重叠。向下滚动可看日型曲线、峰位和日趋势。
4. **智能预测 → 历史回放**固定读取 V2 种子 42 的 14 个测试日。按日期、训练方式、模拟校历影响筛选曲线，表内同时展示两种训练方式。固定模型训练截至 12 月 15 日，仍用截至前一天的历史特征。**实验评估**按全部或考试日期查看两情景、五个种子及模型比较，向下滚动查看稳定性。切换回放条件和评价筛选不改变次日输入。
5. **智能预测 → 次日预测**至少需 15 天。选 C（默认，融合校历）或 B（基础特征），设置普通、考试、放假或校园活动情景，点“生成次日预测”。按当前历史最新一天重新训练，48 个时段同时输出。可导出 CSV。切换历史来源、载入或清空临时数据、更改模型或次日情景，均需重新生成。未生成时备餐页会给出提示。B 的输入不含特殊校历变量。
6. **备餐辅助**按每人次一份标准餐的简化假设，逐半小时向上取整。滑块 0.80 至 1.30，步长 0.05。下载 48 行备餐计划。阴影是各餐峰顶左右连续达到该餐峰值 80% 的左闭右开区间，不参与实验评分。真实需求受购买方式、品类和库存等影响。

## 交付索引

[阶段报告与需求追踪](acceptance.md) · [原始截图与计时](evidence/) · [正式数据来源与许可](../formal/protocol.md) · [冻结实验](../experiments/README.md) · [测试代码](../../tests/test_v2_ui.py)

应用入口为 [app_v2.py](../app_v2.py)。service.py 管理 V2 数据路径、摘要、临时模板、回放筛选和次日预测；pages.py 管理五页及会话；widgets.py 和 style.css 管理视觉组件。benchmark.py 和 browser_check.py 仅供本机复核。

### 复验

~~~powershell
.\.venv\Scripts\python.exe -m pytest tests/test_v2_ui.py -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m v2.ui.benchmark
~~~

可选浏览器验收需要 Windows Edge 和 Playwright，独立于应用依赖。确保 8576 空闲，在新的 PowerShell 窗口运行。验收脚本只更新本阶段 evidence 中对应截图及计时文件；如需保留原证据，请在另一个工作副本复验。

~~~powershell
.\.venv\Scripts\python.exe -m pip install --target .venv/ui-tools playwright==1.66.1
$env:PYTHONPATH=".venv/ui-tools"
.\.venv\Scripts\python.exe -m v2.ui.browser_check
~~~
