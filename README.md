# Advanced Chooser Option Pricing Model

基于真实市场数据、Black-Scholes-Merton（BSM）、Monte Carlo 与机器学习的 JPMorgan 简单欧式 Chooser Option 定价研究。

> **项目状态：** 已完成 PDF 项目计划中的 Week 1-8（按要求不制作 presentation），包括数据管道、BSM/Monte Carlo、两条机器学习路线、时间序列评估、SHAP、历史压力测试、双轨定价工具、经验误差带、OOD 诊断、最终报告和工具演示视频。

## 目录

- [项目简介](#项目简介)
- [Chooser Option 是什么](#chooser-option-是什么)
- [研究进度](#研究进度)
- [核心结果](#核心结果)
- [系统架构](#系统架构)
- [数据来源与口径](#数据来源与口径)
- [定价与机器学习方法](#定价与机器学习方法)
- [快速开始](#快速开始)
- [完整复现流程](#完整复现流程)
- [项目结构](#项目结构)
- [配置、测试与自动化](#配置测试与自动化)
- [局限性与正确解读](#局限性与正确解读)
- [后续路线图](#后续路线图)
- [参考文献](#参考文献)

## 项目简介

Chooser Option（选择期权）允许持有人在未来的选择日决定合约最终作为欧式看涨期权还是欧式看跌期权。它适合研究方向不确定、波动状态变化和事件风险下的衍生品定价，也可作为检验数值方法、波动率预测和数据驱动定价方法的实验平台。

本仓库参考项目说明文档 *Quantitative Research & Trading - Advanced Chooser Option Pricing Model with Real-World Data & Machine Learning*，并在 JPM 数据上完成：

1. 复现论文中的两阶段 BSM/GBM Chooser Option 模拟。
2. 建立 JPM 价格、股息、美债收益率、VIX 和新闻情绪的数据管道。
3. 构建 24 个在估值日可获得的市场、宏观、波动率和情绪特征。
4. 使用高路径数、最优选择边界的 Monte Carlo 价格作为数值参考。
5. 比较传统 BSM 与两条机器学习增强路线。
6. 使用严格的时间顺序划分、purge gap 和时间序列交叉验证控制前视偏差。
7. 输出可复现模型、预测、指标、分层评估和 SHAP 图。

## Chooser Option 是什么

本项目研究具有共同执行价和共同最终到期日的简单欧式 Chooser Option：

- 初始估值日：`t = 0`
- 选择日：`T1 = 0.5` 年
- 最终到期日：`T2 = 1.0` 年
- 执行价：`K = 150 USD`
- 在 `T1` 选择 CALL 或 PUT，在 `T2` 获得所选期权的欧式到期收益

风险中性 GBM 路径为：

```text
S(T) = S(0) × exp((r - q - σ²/2)T + σ√T × Z)
```

其中 `S` 为 JPM 名义现货价格，`r` 为无风险利率，`q` 为连续股息收益率，`σ` 为年化波动率，`Z` 为标准正态随机变量。

论文复现规则在选择日使用 `S(T1) >= K` 判断 CALL/PUT；无套利最优规则使用：

```text
K* = K × exp(-(r - q)(T2 - T1))

if S(T1) >= K*: choose CALL
else:            choose PUT
```

代码同时实现欧式 BSM、简单 Chooser 闭式解、论文规则 Monte Carlo 和最优边界 Monte Carlo，便于交叉验证。

## 研究进度

| 阶段 | 项目计划 | 当前状态 | 主要产物 |
| --- | --- | --- | --- |
| Week 1 | 数据需求、API 测试、初始采集 | 已完成 | 数据规范、API 脚本、原始数据管道 |
| Week 2 | 清洗、对齐、特征工程、自动化 | 已完成 | 24 个模型特征、质量报告、GitHub Actions |
| Week 3 | 原始 BSM 模型复现 | 已完成 | 模型脚本、配置、两个验证 Notebook |
| Week 4 | 基准性能评估 | 已完成 | 101 个样本的 MC 数值基准与分层误差分析 |
| Week 5 | 两条 ML 路线与初始训练 | 已完成 | RF + BSM、直接 GBDT、时序数据集和初始模型 |
| Week 6 | 调参、测试集比较、解释性 | 已完成 | 最终模型、sealed test 指标、SHAP 图 |
| Week 7 | 敏感性分析、应用原型、实时更新 | 已完成 | Route 1 敏感性、联合压力、Streamlit 与真实数据刷新 |
| Week 8 | 工具完善、报告与演示 | 已完成 | 双轨报价、误差带/OOD、最终 PDF、带字幕 MP4（不含 presentation） |

当前仓库是一套可复现的研究与模型评估代码，不是已经上线的实时交易或报价系统。

## 核心结果

### Week 3：论文参数锚点

使用论文参数、500,000 条路径和固定随机种子：

| 指标 | 结果 |
| --- | ---: |
| Paper-rule MC price | 29.226494 |
| MC standard error | 0.043515 |
| 95% confidence interval | [29.141204, 29.311784] |
| CALL choice fraction | 52.5316% |

原论文未披露随机种子，因此无法逐路径复现其表格；本仓库通过固定 seed 保证自身结果可复现，并通过闭式解、put-call parity 和单元测试验证实现。

### Week 4：传统规则的数值基准

Week 3 论文规则模型使用 500,000 条路径；参考值使用 1,000,000 条 antithetic 路径和最优无套利选择边界。

| 指标 | 结果 |
| --- | ---: |
| 样本数 | 101 |
| 日期范围 | 2018-03-29 至 2026-07-09 |
| MAE | 0.044873 |
| RMSE | 0.062522 |
| R² | 0.999998 |
| 平均参考 MC 标准误 | 0.034606 |

这些指标衡量“论文简化选择规则”相对于“同一风险中性 GBM 框架下高精度最优边界 Monte Carlo”的数值误差，**不是相对于真实市场 Chooser Option 成交价的误差**。

### Week 6：最终 sealed test

测试集包含 253 个严格保留的时间顺序样本，日期为 2023-11-30 至 2024-12-02。

| 模型 | MAE | RMSE | R² | 定位 |
| --- | ---: | ---: | ---: | --- |
| Current-volatility BSM baseline | 2.6803 | 3.8104 | 0.9681 | 可部署基准 |
| **Route 1: Random Forest + BSM** | **2.2274** | **3.3224** | **0.9758** | **当前选定路线** |
| Route 2: direct Gradient Boosting | 33.3117 | 38.4176 | -2.2386 | 研究性负基准 |
| Future-volatility BSM oracle | 0.0843 | 0.1108 | 1.0000 | 仅诊断，不可部署 |

Route 1 相比当前波动率 BSM 基准将 MAE 降低约 16.9%、RMSE 降低约 12.8%。在训练期 20 日实现波动率第 80 百分位以上的 20 个测试样本中，Route 1 MAE 为 0.1625，基准为 6.1153。

Route 2 在测试期失败，主要因为树模型难以外推训练范围之外的价格水平。2024 年 JPM 现货显著超出开发期支持范围时，其预测趋于平坦，因此不建议按当前形式部署。

## 系统架构

```mermaid
flowchart TD
    A[JPM nominal/adjusted prices] --> D[Week 1 raw data]
    B[FRED Treasury and VIX] --> D
    C[Alpha Vantage dividends and sentiment] --> D
    D --> E[Week 2 alignment and features]
    E --> F[24 valuation-date features]
    F --> G[Week 3/4 BSM and MC baseline]
    F --> H[Route 1 Random Forest]
    H --> I[Forecast future 20-day volatility]
    I --> J[BSM chooser closed form]
    J --> K[Route 1 price]
    F --> L[Route 2 Gradient Boosting]
    M[Nominal JPM spot] --> L
    L --> N[Direct MC price estimate]
    O[Optimal-boundary MC labels] --> L
    G --> P[Week 6 comparison and SHAP]
    K --> P
    N --> P
```

## 数据来源与口径

### 数据源

| 数据 | 来源 | API Key | 用途 |
| --- | --- | --- | --- |
| JPM 名义/复权 OHLCV | efinance，失败时回退 Yahoo Finance | 否 | 名义价格用于定价；复权价格用于收益特征 |
| JPM 股息 | Alpha Vantage `DIVIDENDS` | 是 | TTM 股息与股息收益率 |
| JPM 新闻情绪 | Alpha Vantage `NEWS_SENTIMENT` | 是 | 公司级日频情绪与覆盖信息 |
| 3M/1Y/10Y 美债收益率 | FRED | 是 | 无风险利率代理、期限利差、利率动量 |
| VIX | FRED `VIXCLS` | 是 | 市场波动状态与相关性特征 |
| 历史 JPM 期权链 | Alpha Vantage `HISTORICAL_OPTIONS` | 高级权限 | 可选市场复制扩展 |

### 时间与对齐政策

- 数据起点：2018-01-01。
- 默认终点：最近一个完全结束的星期五；星期五在 America/New_York 18:00 后才视为完整。
- 可通过 `DATA_END_DATE=YYYY-MM-DD` 固定历史复现终点。
- JPM 交易日是跨数据源对齐的主日历。
- Treasury 与 VIX 最多向前填充 5 个交易日，禁止从未来向后填充。
- `raw_close` 是名义价格，只用于现货状态和定价。
- `adjusted_close` 只用于收益率、动量和实现波动率。
- 非派息日 `dividend=0`。
- 纽约时间 16:00 后、周末或休市日发布的新闻归入下一个交易日。
- 无新闻日情绪设为中性值 0.5，并保留 `jpm_has_news=0`、`jpm_news_count=0`。
- `jpm_sentiment_available` 区分“已覆盖但无新闻”和“历史覆盖缺失”。
- IQR 异常标记只用于诊断，不进入 ML 特征，也不自动删除极端样本。

### 24 个模型特征

| 类别 | 特征 |
| --- | --- |
| 收益与动量 | `daily_return`, `log_return`, `price_momentum_5d`, `price_momentum_20d` |
| 交易量 | `volume_change`, `volume_zscore_20d` |
| 波动率 | `realized_vol_5d`, `realized_vol_20d`, `realized_vol_60d` |
| VIX 与相关性 | `vix_close`, `vix_change_5d`, `jpm_vix_corr_20d`, `jpm_vix_corr_60d` |
| 利率 | `treasury_3m`, `treasury_1y`, `treasury_10y`, `term_spread_10y_3m`, `rate_momentum_5d` |
| 股息 | `dividend_ttm`, `dividend_yield_ttm` |
| 新闻情绪 | `jpm_sentiment_score`, `jpm_news_count`, `jpm_has_news`, `jpm_sentiment_available` |

完整定义和单位见 `docs/feature_dictionary.md`。

## 定价与机器学习方法

### BSM 与 Monte Carlo

`scripts/chooser_bsm.py` 实现带连续股息的欧式 CALL/PUT BSM、简单 Chooser 闭式解、风险中性漂移、最优选择阈值，以及论文规则/最优边界 Monte Carlo。闭式解用于确定性校验，MC 输出包括标准误、95% 置信区间和 CALL 选择比例。

Week 4 与 Week 5 中的 `actual_mc_price` 是模拟标签，不是实际市场成交价。

### Route 1：预测波动率，再用 BSM 定价

1. 输入估值日 `t` 可获得的 24 个特征。
2. Random Forest 预测 `t+1` 至 `t+20` 的年化实现波动率。
3. 目标在 log space 建模，预测后指数还原并限制在合理范围。
4. 将预测波动率输入简单 Chooser 闭式解得到价格。

这条路线保留金融定价结构，是 Week 6 最终选定模型。

### Route 2：直接预测 Monte Carlo 价格

Gradient Boosting 使用 `raw_close` 和 24 个估值日特征，直接预测最优边界 MC 价格；训练目标是 `log(actual_mc_price / 150)`。该路线测试期外推较差，目前仅作为研究性对照。

### 标签与防泄漏

Route 1 目标为：

```text
future_vol(t) = sqrt(252/20 × Σ r(t+i)²), i = 1...20
```

当前日期收益不进入目标。Route 2 标签使用 100,000 条 antithetic 路径、固定 seed `20250823`、common random numbers 和最优选择边界，并逐行保留 MC 不确定性。

| 分区 | 样本数 | 日期范围 |
| --- | ---: | --- |
| Train | 1,156 | 2018-03-29 至 2022-10-28 |
| Purge gap | 20 | Train 与 Validation 隔离 |
| Validation | 232 | 2022-11-29 至 2023-10-31 |
| Purge gap | 20 | Validation 与 Test 隔离 |
| Test | 253 | 2023-11-30 至 2024-12-02 |

Week 6 在训练集使用 5 折 `TimeSeriesSplit`，每折设置 20 日 gap；选参后在 Train + Validation 重训，只对 sealed Test 评估一次。常数特征删除等预处理封装在 scikit-learn pipeline 中，避免跨分区拟合。

## 快速开始

### 环境要求

- Python 3.12（推荐）
- Git
- 重新下载数据时需要 FRED 与 Alpha Vantage API Key

### Windows PowerShell

```powershell
git clone <repository-url>
cd chooser-option-pricing
python -m venv .venv

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`Set-ExecutionPolicy -Scope Process` 只影响当前 PowerShell 窗口。也可以不激活环境，直接运行：

```powershell
.\.venv\Scripts\python.exe scripts\chooser_bsm.py
```

### macOS / Linux

```bash
git clone <repository-url>
cd chooser-option-pricing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### API Key

只运行本地 BSM、已有结果和单元测试时不需要 Key。重新下载数据时：

```powershell
Copy-Item .env.example .env
```

编辑 `.env`：

```dotenv
FRED_API_KEY=your_fred_api_key_here
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_api_key_here
```

`.env` 已被 Git 忽略。不要提交真实 API Key。

### 最小验证

```powershell
python scripts\chooser_bsm.py
python -m pytest -q
```

第一条命令生成 `week 3 results/chooser_bsm_results.json`；第二条运行 68 个离线可复现测试。三个外部 API 连通性检查在缺少密钥或数据源不可达时会标记为 skipped；可通过 `python scripts\test_api_connections.py` 单独执行严格的实时检查。

## 完整复现流程

以下命令均从仓库根目录执行。

### 1. 测试 API 与下载原始数据

```powershell
python scripts\test_api_connections.py
python scripts\pull_raw_data.py
```

如需固定历史终点：

```powershell
$env:DATA_END_DATE = "2024-12-31"
python scripts\pull_raw_data.py
```

### 2. 构建 Week 2 特征数据集

```powershell
python scripts\preprocess_data.py
```

输出：

- `data/processed/chooser_features_full.csv`
- `data/processed/chooser_features_model_ready.csv`
- `data/processed/data_quality_report.json`

### 3. 复现 Week 3 Chooser BSM

```powershell
python scripts\chooser_bsm.py
```

参数位于 `config/week3_bsm_chooser.json`。

### 4. 运行 Week 4 正式 Monte Carlo 评估

```powershell
python scripts\evaluate_week4_monte_carlo.py
```

默认计算量较大：101 个估值日，每个预测 500,000 条路径，每个参考值 1,000,000 条路径。输出：

- `week 4 results/monte_carlo_evaluation.csv`
- `week 4 results/week4_monte_carlo_metrics.json`

### 5. 可选历史期权市场复制

```powershell
python scripts\pull_jpm_options.py
python scripts\evaluate_week4_market_replication.py
```

该扩展依赖 Alpha Vantage `HISTORICAL_OPTIONS` 高级权限。免费账户无法访问时，不影响正式 Week 4 MC 基准。

### 6. 生成 Week 5 标签与初始模型

```powershell
python scripts\generate_week5_mc_labels.py
python scripts\train_week5_models.py
```

输出包括 `data/modeling/*.csv`、`week 5 results/models/*.pkl` 和初始指标。

### 7. Week 6 调参与 sealed test

```powershell
python scripts\tune_week6_models.py
```

该步骤执行时间序列随机搜索、最终重训、sealed test 评估和预测图生成。

### 8. SHAP 解释

```powershell
python scripts\explain_week6_models.py
```

输出 `week 6 results/feature_importance.csv` 以及两条路线的 SHAP bar/beeswarm 图。

### 9. Week 7 第一部分：敏感性与历史 worst-case 测试

```powershell
python scripts\analyze_week7.py
```

该分析包含两部分。单变量敏感性部分固定论文合约参数，使用 Week 6 最终 Route 1 模型，对 24 个输入特征逐一进行 P10/P25/P50/P75/P90 扰动。历史 worst-case 部分从真实数据筛选 VIX 五日涨幅至少 50% 的日期，以及 1 年期美债收益率较过去 126 个交易日低点上升至少 200 bp 的日期；它锁定 Week 6 选定的 Random Forest 结构和超参数，使用带 20 日 purge gap 的月度 expanding-window 复训，将 Route 1 与 current-vol BSM 进行无前视偏差比较。

### 10. Week 7 Streamlit 工具与真实数据刷新

```powershell
python -m streamlit run app.py
```

应用把论文滚动合约固定为 `K=150`、`T1=0.5`、`T2=1.0`。每天首次启动会检查一次最新完整交易日数据：纽约时间工作日 18:00 后目标为当天，否则回退一个工作日，周末回退至星期五。实际 valuation date 取最新完整特征行；spot、1 年期 Treasury、股息率和 24 个模型特征严格来自同一行，再由 Route 1 预测未来 20 日波动率并输入 BSM chooser 定价。刷新失败时继续使用最近可用数据并显示警告。

默认关闭 Manual override；开启后只能覆盖 spot、rate 和 dividend yield，并把结果标记为 scenario quote，不改变论文合约或模型特征。敏感性与 historical worst-case 面板仍展示预计算研究结果。

如需强制切换到缓存的建模数据且不调用 API：

```powershell
python scripts\refresh_week7_data.py --use-cached
```

单独刷新数据：

```powershell
python scripts\refresh_week7_data.py
```

该手动命令会绕过每日自动尝试限制，复用已有下载与预处理管道，并把目标日期、实际数据日期、刷新模式、步骤结果、失败原因和日志摘要保存到 `week 7 results/data_refresh_status.json`。运行前需在被 Git 忽略的 `.env` 中配置真实 FRED 与 Alpha Vantage Key；`.env.example` 仅含占位符。

### 11. Week 8 最终工具与交付

```powershell
python scripts\build_week8_artifacts.py
$env:WEEK7_AUTO_REFRESH = "0"
python -m streamlit run app.py
```

Week 8 页面同时给出 current-volatility BSM 与 Random Forest volatility + BSM 报价，并显示基于 Week 6 sealed test 残差第 90 百分位的历史绝对误差带。该误差带是描述性经验区间，不是置信区间。页面还会把最新输入与 train + validation 的 min/max 支持范围比较；越界时保留两种报价但提示优先参考传统 BSM。

应用运行后，可在另一个 PowerShell 窗口重建最终交付：

```powershell
python scripts\build_week8_demo_video.py --url http://localhost:8501
python scripts\build_week8_report_pdf.py
```

最终报告位于 `output/pdf/week8_final_report.pdf`，5-10 分钟英文字幕工具演示位于 `output/video/week8_tool_demo.mp4`。项目按要求不包含 presentation deck。

## 项目结构

```text
chooser-option-pricing/
├── .github/workflows/data_pipeline.yml # 每周数据更新
├── config/                             # Week 2-7 配置
├── data/
│   ├── raw/                            # API 原始数据，Git 忽略
│   ├── processed/                      # Week 2 数据，Git 忽略
│   └── modeling/                       # Week 5 标签与建模数据
├── docs/                               # 数据、模型、验证与周报
├── notebooks/                          # Week 3 模型与验证 Notebook
├── scripts/
│   ├── chooser_bsm.py                  # BSM/MC 核心定价
│   ├── pull_raw_data.py                # 数据采集
│   ├── preprocess_data.py              # 对齐与特征工程
│   ├── evaluate_week4_monte_carlo.py   # 正式 MC 基准
│   ├── pull_jpm_options.py             # 可选历史期权数据
│   ├── generate_week5_mc_labels.py     # 未来波动率与 MC 标签
│   ├── train_week5_models.py           # 初始 RF/GBDT
│   ├── tune_week6_models.py            # 调参与 sealed test
│   ├── explain_week6_models.py         # SHAP 输出
│   ├── analyze_week7.py                # Route 1 敏感性与历史 worst-case 测试
│   ├── week7_app_support.py             # Streamlit 数据与定价辅助函数
│   ├── refresh_week7_data.py            # 真实数据刷新与状态记录
│   ├── build_week8_artifacts.py         # 锁定误差带、支持范围与诊断
│   ├── build_week8_report_pdf.py        # 生成 13 页英文报告
│   └── build_week8_demo_video.py        # 生成 1080p 英文字幕演示视频
├── app.py                               # Week 8 双轨定价与诊断仪表板
├── tests/                              # 定价、数据、ML 与情景测试
├── week 3 results/                     # 论文参数结果
├── week 4 results/                     # 基准结果
├── week 5 results/                     # 初始模型与清单
├── week 6 results/                     # 最终模型、指标与图表
├── week 7 results/                     # 敏感性、历史 worst-case 结果与图表
├── .env.example
├── requirements.txt
└── README.md
```

## 配置、测试与自动化

### 配置文件

| 文件 | 控制内容 |
| --- | --- |
| `config/preprocessing.json` | 时间范围、年化因子、填充限制、rolling windows |
| `config/week3_bsm_chooser.json` | 论文参数、路径数、seed |
| `config/week4_baseline.json` | 合约、MC 评估、状态和市场复制参数 |
| `config/week5_ml.json` | 特征、标签、时序划分、初始模型 |
| `config/week6_tuning.json` | TimeSeriesSplit、搜索空间和输出路径 |
| `config/week7_analysis.json` | Route 1 单变量敏感性、历史极端事件规则和输出路径 |

不同脚本会重写对应结果文件。若需保留实验，请先复制结果目录，并记录 Git commit、配置和数据截止日。

### 测试

```powershell
python -m unittest discover -s tests -v
```

测试覆盖定价恒等式、选择边界、随机数可复现性、动态日期、数据对齐、名义/复权口径、新闻映射、MC 指标、未来目标、purge gap、特征泄漏与保存结果一致性。

### GitHub Actions

`.github/workflows/data_pipeline.yml` 每周一 06:00 UTC 自动运行，也支持手动触发。工作流使用 Python 3.12，安装依赖、运行测试、恢复上一次成功的原始数据 artifact、增量更新最新完整周，并上传保留 30 天的数据集 artifact。API Key 通过 GitHub Secrets 提供。

## 常见问题

### PowerShell 禁止运行 `Activate.ps1`

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

或不激活，直接调用：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 找不到 Python

安装 Python 3.12 后重新打开终端，并检查：

```powershell
python --version
```

### 数据下载失败

检查 `.env`、API 配额、网络和 Key 权限。JPM 价格会从 efinance 自动回退 Yahoo Finance；Alpha Vantage 免费额度无法保证一次重建全部历史新闻，因此管道会记录覆盖区间并增量更新。

### 历史期权接口提示 premium

这是可选扩展的权限限制。正式 Week 4 评估使用已完成的 MC 数值参考，不依赖该接口。

## 局限性与正确解读

1. **不是盘中实时报价系统。** 当前 Streamlit 使用最新完整日频数据进行每日重估，仅为研究原型，尚无生产级 API 或服务监控。
2. **`actual_mc_price` 不是市场成交价。** 它是风险中性 GBM 下的最优边界 MC 均值。
3. **固定合约跨多年。** 执行价始终为 150 USD，长期价格变化改变 moneyness，并让直接树模型面临外推问题。
4. **波动率代理有限。** 实现波动率和 VIX 不能替代完整隐含波动率曲面。
5. **模型假设有限。** 当前 BSM/GBM 不包含随机波动率、跳跃、交易成本、流动性和离散对冲误差。
6. **MC 标签有抽样误差。** 标准误和置信区间应随结果一起解读。
7. **情绪覆盖不均。** 免费 API 的历史限制通过 `jpm_sentiment_available` 显式标记。
8. **小样本分层需谨慎。** Week 6 中 VIX-high 仅 3 条、no-news 仅 8 条。
9. **SHAP 不是因果解释。** 它描述模型如何使用特征，不证明变量导致价格变化。

本项目仅用于研究和教学，不构成投资或交易建议。

## Week 8 完成内容与后续研究

### Week 7：高级分析与工具原型

- 基于真实历史日期的 50% VIX spike 与累计 200 bp rate spike 检验
- 对 spot、strike、maturity、choice time、rate、dividend、volatility 的敏感性分析
- 更完整的情绪与 VIX 影响分析
- Streamlit 或 FastAPI 原型
- 实时/增量数据刷新与状态显示

### Week 8：工具与最终交付（已完成）

- BSM baseline 与 Route 1 双定价
- 历史模型误差带与 train+validation OOD 诊断
- 价格趋势、敏感性和模型表现仪表板
- 受控市场情景输入与校验
- 10-15 页英文研究报告与 5-10 分钟字幕演示视频；按要求不制作汇报 Deck

Route 2 若继续研究，建议使用覆盖多个 `spot/strike`、期限和波动状态的 MC 网格，或预测具有金融结构约束的残差，而不是直接对固定合约价格做树模型外推。

## 参考文献

- Huang, Z., Wang, X., & Wan, W. (2021). *Exploration of JPMorgan Chooser Option Pricing*.
- Rubinstein, M. (1991). *Chooser Options*.
- Hull, J. C., & White, A. (1987). *The Pricing of Options on Assets with Stochastic Volatilities*.
- Gu, S., Kelly, B., & Xiu, D. (2020). *Empirical Asset Pricing via Machine Learning*.
- Bakshi, G., Cao, C., & Chen, Z. (1997). *Empirical Performance of Alternative Option Pricing Models*.

`docs/` 目录包含各阶段的数据规范、特征定义、模型架构、验证报告和比较分析；根目录保留相关论文 PDF 供研究参考。
