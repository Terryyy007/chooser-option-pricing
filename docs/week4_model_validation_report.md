# Week 4 模型验证报告

## 1. 结论

按照主管老师确认的口径，本报告将高路径数蒙特卡洛模拟均值定义为
`actual_mc_price`。Week 3 论文规则模型使用 500,000 条路径产生预测；参考价格使用
1,000,000 条路径、antithetic sampling 和无套利最优选择边界产生。

正式评估覆盖 2018-03-29 至 2026-07-09 的 101 个约月度样本，并强制包含
2021-08-23。评估状态为 `complete`。

## 2. 价格定义

### BSM 模型预测

沿用 Week 3 论文复现方法：

```text
if S(T1) >= K: choose CALL
else:          choose PUT
```

每个样本使用 500,000 条路径，取贴现 payoff 均值作为
`bsm_prediction`。

### 蒙特卡洛参考 actual price

参考模拟使用正确的无套利选择边界：

```text
K* = K exp(-(r-q)(T2-T1))
if S(T1) >= K*: choose CALL
else:           choose PUT
```

每个样本使用 1,000,000 条路径和 antithetic sampling。输出包括价格、标准误和
95% 置信区间。该数值是老师认可的模拟参考价，不是独立市场成交价。

## 3. 总体误差

| 指标 | 结果 |
|---|---:|
| 样本数 | 101 |
| MAE | 0.044873 |
| RMSE | 0.062522 |
| Mean Error | -0.007458 |
| Max Absolute Error | 0.191725 |
| R² | 0.999998 |
| actual MC 平均标准误 | 0.034606 |

误差量级与蒙特卡洛标准误接近。因此这些指标主要反映论文选择规则近似与抽样误差，
不能解释为相对真实市场成交价的定价误差。

## 4. 2021-08-23 Week 3 锚点

使用 Week 3 原始参数和原始 seed：

| 指标 | 结果 |
|---|---:|
| Week 3 BSM 预测 | 29.226494 |
| 预测标准误 | 0.043515 |
| actual MC price | 29.126224 |
| actual MC 标准误 | 0.030650 |
| actual MC 95% CI | [29.066150, 29.186298] |
| 预测误差 | 0.100270 |

Week 3 预测高于参考价，主要原因是论文使用 (K=150) 作为选择边界，而无套利边界约为
(K^*=151.64)。

## 5. 高波动分析

高波动定义为 `VIX >= 24.06`，即完整样本的第 80 百分位。

| 波动状态 | 样本数 | MAE | RMSE |
|---|---:|---:|---:|
| high | 24 | 0.058380 | 0.077205 |
| normal | 77 | 0.040664 | 0.057180 |

高波动期 MAE 和 RMSE 均更高，说明固定波动率、简化选择边界及蒙特卡洛 payoff 方差在
压力市场中会放大基准误差。

## 6. 情绪缺口分析

| 情绪覆盖状态 | 样本数 | MAE | RMSE |
|---|---:|---:|---:|
| available | 82 | 0.034702 | 0.045713 |
| unavailable | 19 | 0.088772 | 0.108449 |

情绪不可用样本的误差更高，但不能据此认定情绪是误差原因：这些样本集中于较晚时间段，
同时存在价格水平、moneyness 和波动状态差异。BSM 本身不使用情绪变量，这一结果应作为
Week 5/6 ML 模型的分层基准。

## 7. 主要限制

1. actual price 与预测均来自同一风险中性 GBM 框架，不是独立市场标签。
2. 参考 MC 本身仍有抽样误差，平均标准误为 0.034606。
3. 固定 150 美元执行价跨越多年，moneyness 随 JPM 长期价格趋势变化。
4. 20 日实现波动率是后视估计，不代表完整隐含波动率曲面。
5. BSM 不包含跳跃、随机波动率或情绪冲击。

## 8. 复现方式

```powershell
& '.venv\Scripts\python.exe' scripts\evaluate_week4_monte_carlo.py
& '.venv\Scripts\python.exe' -m unittest discover -s tests -v
```

机器可读结果：`week 4 results/week4_monte_carlo_metrics.json`。

逐样本结果：`week 4 results/monte_carlo_evaluation.csv`。

JPM 两期权市场复制代码仍作为后续扩展保留，但不再是本次 Week 4 完成的前置条件。
