# Week 3 - BSM Chooser Model Replication

## Deliverables

- `notebooks/week3_bsm_chooser_model.ipynb`: paper-style model.
- `notebooks/week3_validation.ipynb`: parameter and payoff validation.
- `config/week3_bsm_chooser.json`: Table 2 parameters.
- `scripts/chooser_bsm.py`: reusable simulation code.

## Method

The model simulates the stock price over two periods:

```text
S(T) = S(0) exp((alpha - sigma^2/2)T + sigma sqrt(T)Z)
```

Here `alpha = r - q`.

At `T1`, the paper's rule is:

```text
if S(T1) >= K: choose CALL
else:          choose PUT
```

The selected option payoff is calculated at `T2` and discounted to time zero.
The paper does not report its random seed, so its Table 3 stock paths cannot be
reproduced exactly; the reported payoff calculations can be validated.
