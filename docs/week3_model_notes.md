# Week 3 - BSM Chooser Model Replication

## Deliverables

- `notebooks/week3_bsm_chooser_model.ipynb`: functional BSM chooser model.
- `notebooks/week3_validation.ipynb`: closed-form, Monte Carlo, and paper-table validation.
- `config/week3_bsm_chooser.json`: the paper's Table 2 parameters and reproducible simulation controls.
- `scripts/chooser_bsm.py`: reusable, tested implementation used by both notebooks.

## Contract

The implementation prices a simple European chooser. At time `choice_time`,
the holder chooses a European call or put with the same strike and final
maturity.

The correct choice compares the two remaining option values. By put-call
parity, the call is selected when

```text
S(choice_time) >= K exp(-(r-q)(maturity-choice_time)).
```

The closed form is

```text
chooser = call(S, K, maturity)
        + exp(-q * remaining_time)
          * put(S, K exp(-(r-q) * remaining_time), choice_time).
```

## Replication boundary

Huang, Wang, and Wan (2021) select the call whenever the choice-date stock
price exceeds the unadjusted strike. The `paper_replication` simulation mode
preserves that rule. The `optimal` mode uses the economically correct rule.

The paper reports ten simulated paths in Table 3 but does not report the
random seed or the drift `alpha` in its simulation equation. Exact path-level
reproduction is therefore not identifiable. The validation notebook instead:

1. checks the reported payoff arithmetic;
2. uses every Table 2 parameter;
3. compares seeded risk-neutral Monte Carlo with the analytical chooser price;
4. reports the difference caused by the paper's simplified decision rule.

The simulation output is a discounted expected payoff, which is a price. A
single terminal payoff from Table 3 is not itself an option price.
