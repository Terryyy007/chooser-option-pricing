# Week 4 周报 - Baseline Model Performance Evaluation

## 一、交付内容在哪里

| 交付内容 | 路径 |
|---|---|
| Week 4 模型验证报告 | `docs/week4_model_validation_report.md` |
| BSM 性能基准文档 | `docs/week4_performance_benchmark.md` |
| 蒙特卡洛参考价评估器 | `scripts/evaluate_week4_monte_carlo.py` |
| 优化后的 BSM/chooser 代码 | `scripts/chooser_bsm.py` |
| Week 4 配置 | `config/week4_baseline.json` |
| 101 个样本的预测与 actual MC price | `week 4 results/monte_carlo_evaluation.csv` |
| MAE/RMSE 与分层指标 | `week 4 results/week4_monte_carlo_metrics.json` |
| 自动化测试 | `tests/test_chooser_bsm.py`、`tests/test_week4_baseline.py` |
| 本周周报 | `docs/week4_weekly_report.md` |

## 二、流程上我做了什么

### 1. 明确 Week 4 的价格口径

我根据主管老师的意见，将高路径数蒙特卡洛均值作为 Week 4 的 actual price。它是模型
框架内的参考价格，不再要求取得 JPM chooser 市场成交数据。

### 2. 保留 Week 3 预测逻辑

模型预测继续复用 Week 3 的论文规则：在选择日比较 (S(T_1)) 与执行价 (K)，选择
call 或 put。每个样本使用 500,000 条路径，因此 2021-08-23 的预测仍为 29.226494，
与 Week 3 结果一致。

### 3. 构造 actual MC price

我新增了最优 chooser 蒙特卡洛模拟，使用无套利边界：

```text
K* = K exp(-(r-q)(T2-T1))
```

每个 actual price 使用 1,000,000 条 antithetic 路径，同时保存标准误和 95% 置信区间。
这样可以降低抽样噪声，并明确参考价自身的不确定性。

### 4. 建立多日期评估样本

我从 2018-03-29 至 2026-07-09 按约 21 个交易日抽取一次，共得到 101 个样本，并强制
加入 2021-08-23。每个日期使用当日 JPM 现货、Treasury、20 日实现波动率和股息率。

### 5. 计算总体 MAE/RMSE

逐样本误差定义为：

```text
error = Week 3 paper-rule prediction - actual MC price
```

最终结果：

- MAE：0.044873；
- RMSE：0.062522；
- Mean Error：-0.007458；
- 最大绝对误差：0.191725；
- R²：0.999998。

2021-08-23 锚点的预测为 29.226494，actual MC price 为 29.126224，绝对误差为
0.100270。

### 6. 分析高波动与情绪缺口

我使用 VIX 24.06 作为高波动阈值。高波动期 RMSE 为 0.077205，正常期为
0.057180，说明压力市场中的误差更高。

情绪可用样本 RMSE 为 0.045713，情绪不可用样本为 0.108449。该差异只作为描述性
基准，不能解释为情绪的因果影响，因为两个样本组还存在时间和市场状态差异。

### 7. 验证结果

我为无套利选择边界、最优蒙特卡洛与闭式解一致性、样本日期选择、复制报价插值和误差
指标增加了测试。仓库全量 31 项单元测试全部通过，正式评估可以通过单条命令复现。

## 三、本周结论

Week 4 已按老师认可的模拟 actual price 口径完成，并形成可复现的 MAE、RMSE、高波动
分层和情绪覆盖分层结果。需要强调：当前指标衡量的是 BSM/GBM 框架内部的选择规则和
蒙特卡洛数值误差，不是相对独立市场成交价格的模型误差。
