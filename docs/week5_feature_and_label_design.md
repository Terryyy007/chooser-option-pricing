# Week 5 Feature and Label Design

## Feature policy

No new market feature family was introduced in Week 5. The implementation imports the exact 24-feature list designed in Week 2 from `config/week5_ml.json` and validates every required column before training.

The following safeguards are implemented:

- nominal `raw_close` is used as spot; adjusted prices remain limited to return-derived Week 2 features;
- full-sample IQR diagnostic flags are excluded;
- future volatility is a target and never a predictor;
- Monte Carlo prices, standard errors, and confidence intervals are never predictors;
- `VarianceThreshold` is fitted within each pipeline to remove constant columns such as sentiment availability in the fully covered 2018-2024 window;
- all rows after 2024-12-31 are excluded because their JPM news coverage is unavailable;
- no scaler, imputer, selector, or model is fitted on validation or test data.

## Forward-target construction

The target uses squared log returns for t+1 through t+20. A unit test verifies that the current return is excluded and that the last 20 rows have no target. The split logic purges 20 rows before the validation and test boundaries so a target window cannot cross partitions.

## Monte Carlo quality controls

The label generator uses a fixed seed (`20250823`), 100,000 antithetic paths, the optimal chooser boundary, and common random numbers. The resulting 1,681-label dataset has:

- mean Monte Carlo standard error: 0.088872 USD;
- maximum Monte Carlo standard error: 0.764338 USD;
- preserved per-row path count, seed, confidence interval, and call-choice fraction.

The larger maximum occurs in the COVID volatility tail. It is less than one percent of the corresponding high-price observations, but downstream reports retain MC uncertainty rather than presenting labels as exact market transactions.

## Output datasets

- `data/modeling/week5_mc_labels.csv`: compact label and simulation-audit table.
- `data/modeling/week5_model_dataset.csv`: Week 2 fields, forward target, split assignment, and MC labels.
- `week 5 results/dataset_manifest.json`: feature and label provenance.
- `week 5 results/split_manifest.json`: exact split sizes and date boundaries.
