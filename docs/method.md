# From observed sales to a release decision

## Forecast contract

A planner needs a one-week-ahead estimate of gross units sold for each established product. The UK sales file has no inventory position or lost-sales labels. A prediction below sales is an underforecast. It cannot establish a stockout.

| Period | Mondays | Role |
| --- | --- | --- |
| Initial history | 7 Dec 2009 – 13 Jun 2011 | Freeze the product cohort and construct trailing features |
| Validation | 20 Jun – 5 Sep 2011 | Choose the lowest-WAPE baseline and lowest-WAPE learned model |
| Test | 12 Sep – 28 Nov 2011 | Compare the two selected approaches on 12 subsequent weeks |
| Scoring example | 5 Dec 2011 | Issue a batch for the week following the complete history, without evaluating it |

Each run retrains on an expanding window. After a target week ends, its observed labels can enter the next fit. Model families and parameters stay fixed. This models weekly retraining with immediate labels. Late data in operations would require point-in-time arrival records, which this dataset lacks.

## Models and features

- **Four-week mean** averages the preceding four calendar weeks with observations. A blank week is skipped within the window.
- **Seasonal baseline** uses the value 52 weeks earlier and falls back to the trailing average when that value is unavailable.
- **Bagged Elastic Net** averages eight regularized linear models on 85% bootstrap samples drawn with replacement from earlier product-weeks. Each fits its own scaler. The penalty strength is 0.025 with an L1 fraction of 0.25. Non-calendar numeric inputs and targets use log(1 + value). The prediction is transformed back and floored at zero. Log-scale fitting can damp large spikes and contribute to negative bias.
- **XGBoost** pools all products with a histogram tree method. It fits 100 depth-five trees, learning rate 0.07, row subsampling 0.85 and column subsampling 0.9. Absolute-error loss matches the numerator of WAPE. It does not directly optimize the weighted loss in this scenario.

Both learned models share lags of 1, 2, 4 and 52 weeks, trailing means, medians and standard deviations over 4, 8, 13 and 26 weeks, recent activity, a prior-year rolling mean, annual availability flag and sine/cosine calendar terms. The earliest 13 weeks are warm-up. Zero can be a genuine label. Missing labels are omitted from fitting. Missing raw inputs use −1 for trees and are clipped to zero before the log transform in the linear model. The prior-year indicator helps distinguish absent annual history.

[Model code](../forecast/models.py) derives inputs strictly before each target. [Tests](../tests/test_retail.py) alter future outcomes and check that past features do not change. A separate test checks batch predictions against a backtest at the same date. All four predictions are rounded to four decimals before scoring.

## Measure the trade-off

For forecast minus observed units, define over as the sum of positive differences, and under as the sum of the absolute values of negative differences. Let volume be total observed units.

| Measure | Formula | Interpretation |
| --- | --- | --- |
| WAPE (%) | 100 × (over + under) / volume | Overall error relative to units sold |
| Bias (%) | 100 × (over − under) / volume | Directional error |
| MAE | (over + under) / product-weeks | Typical error scale in units per observation |
| Scenario loss | over + penalty × under | Relative points under stated assumptions |

Percentage metrics need positive total volume. Use the ratio of sums so a zero-sales product-week still contributes its absolute error. For the chosen pair, the break-even penalty is (baseline over − challenger over) / (challenger under − baseline under), about 1.49. At equal penalties Elastic Net lowers loss by 10.03%. At double the penalty its loss is 6.80% higher.

The review rule requires a positive lower estimate of the paired WAPE gain and no increase in loss at a penalty of two. For uncertainty, resample the same weeks for both forecasts in adjacent two-week circular blocks, six blocks per sample, 4,000 draws, seed 551. Recompute each ratio on the sampled units. The central 95% bootstrap range of the gain is 0.41 to 13.76 percentage points. Only 12 test weeks are available. This range is descriptive and sensitive to block length, seasonality and extreme orders.

Elastic Net fails the second condition. The same bias was visible on validation. For a follow-up, establish a penalty with the planning team, select by that loss on validation and test a quantile forecast. With constant under/over penalties of two and one, the target quantile is two-thirds. Reserve a new time window before making another release decision.

## Operate a batch

Use `python -m forecast.score --input data/weekly.csv --out build/next_week.csv`. Supply one row per Monday and SKU in columns `week,sku,units`, at least 53 consecutive weeks, a fixed assortment and a fully observed last week. Keep codes as text. Units must be finite nonnegative integers, with a full week of blanks for each explicitly unknown interval. Duplicate keys, missing rows, partial gaps and invalid dates fail validation. Use the sample data only for the historical demonstration.

`python -m forecast.replay` creates two local inputs and two distinct forecast versions in a SQLite database. The withheld sales are a deliberate simulation. A transaction adds all rows before changing the active version. Identical input and output fingerprints make a retry a no-op. A new version needs the current parent. A stale attempt cannot displace a correction. The ledger retains fingerprints and predictions. Each example input is also written as a CSV.

The ledger demonstrates one local writer workflow. A production system would also need immutable input storage, job and code version identifiers, access controls, arrival-time contracts, monitoring and a recovery procedure tested with the actual orchestrator. Forecast differences at four decimals may have no operational importance. The replay separately counts changes of at least one unit.

## Reproducibility

The bundled reference run used Python 3.12 on Linux x86-64, the packages in requirements.txt, single-threaded numerical libraries and a fixed seed of 412 for both learned models. Small floating point changes can occur across hardware or builds. Run the SQL check on the same output folder as the Python evaluation. A different winning pair requires a fresh review of the narrative before generating the report.
