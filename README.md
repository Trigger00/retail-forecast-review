# Retail Forecast Review

**Should a retailer replace its four-week average with a machine learning forecast?**

The validation winner, bagged Elastic Net, reduced absolute forecast error in 9 of 12 later weeks. It also predicted too few units. When the penalty for one missing unit is twice the penalty for an extra unit, the simple average wins this comparison.

[Read the one-page case study](docs/Retail_Forecast_Case_Study.pdf) · [Inspect the model code](forecast/models.py) · [Review the data audit](data/audit.json) · [Check the SQL](sql/scorecard.sql)

![A line chart shows a 10.03% decrease in weighted loss at equal penalties. The advantage disappears around 1.49 times. At twice the penalty, loss increases by 6.80%.](docs/penalty.svg)

**Try the decision yourself.** Download [the self-contained HTML report](docs/index.html) with GitHub’s download button and open it locally. Set the penalty to 1.0, then 2.0. Switch models or inspect one product. The report needs no server, account or network access.

## The decision

The study follows 300 established products in a UK online retailer’s historical transactions. Every Monday the pipeline trains on previous weeks and predicts sales for the next seven days. Model selection uses twelve validation weeks. The following twelve weeks cover 3,600 product-week observations and 361,077 units sold.

| Forecast | Validation WAPE | Test WAPE | Test bias | Loss at 2× |
| --- | ---: | ---: | ---: | ---: |
| Four-week average | **66.90%** | 63.31% | −7.91% | 357,163 |
| Same week a year earlier | 101.63% | 98.32% | +38.45% | 463,085 |
| Bagged Elastic Net | **57.47%** | 56.96% | −40.40% | 381,446 |
| XGBoost | 58.15% | 55.67% | −28.86% | 353,643 |

Bold scores mark the validation winners within each group. Weighted absolute percentage error (WAPE) divides the sum of absolute product-level errors by the sum of sales. Negative bias means the forecast fell short overall. Loss uses illustrative points, with two for each unit too few and one for each unit too many.

**Keep the four-week average for the specified comparison.** Elastic Net improved WAPE by 6.35 percentage points, yet increased weighted loss by 6.80%. XGBoost had the best final score. Selecting it after inspecting the test period would turn the test into another validation set. A follow-up should select by the business objective and evaluate on fresh dates.

## What happens when sales arrive late?

A [replay simulation](forecast/replay.py) withholds 1,581 units of one product in the last observed week, then restores them. The pipeline retrains, keeps both forecast versions and rejects an attempt to replace the correction with a stale batch.

The result illustrates a subtle difference between a local average and a shared model. The correction changed one four-week mean. It changed 267 of the pooled linear model’s forecasts at four decimal places, but only one moved by a whole unit or more. [Inspect the replay output](results/replay.json).

The SQLite example stores an input fingerprint, an output fingerprint and a parent for each version. The active pointer moves only after the full batch is written. Tests simulate a failure partway through a write and check that the prior batch remains active.

## Run locally

Use Python 3.12. The repository includes a compact, aggregated panel, the predictions and the report. No download of the original workbook is needed for the standard run.

```sh
python -m venv .venv
# Activate on Linux or macOS
source .venv/bin/activate
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1 instead
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m forecast.verify
```

Reproduce the experiment without overwriting the saved reference results.

```sh
python -m forecast.evaluate --out build/review
python -m forecast.verify --results build/review
python -m forecast.report --results build/review --out build/review.html
python -m forecast.curve --results build/review --out build/penalty.svg
python -m forecast.score
python -m forecast.replay
```

Open `build/review.html`. The scoring command writes 300 next-week forecasts to `build/next_week.csv`. The replay produces a version history in `build/replay/runs.sqlite`. Run it twice to exercise the retry path. See [the method and data contract](docs/method.md) for assumptions, model settings and ways to test failure cases.

## Check each claim

| Question | Evidence |
| --- | --- |
| How were the overlapping sheets and gaps handled? | [Source preparation](forecast/prepare.py) · [Data provenance](data/README.md) |
| Can the forecast use next week’s sales by mistake? | [Feature computation](forecast/models.py) · [Time and data tests](tests/test_retail.py) |
| Which rule recommended keeping the baseline? | [Backtest and decision](forecast/evaluate.py) · [Machine-readable results](results/metrics.json) |
| Can another tool reproduce the scores? | [Row-level predictions](results/predictions.csv) · [SQL verification](forecast/verify.py) |
| What happens if a write fails? | [Atomic batch tests](tests/test_replay.py) · [Continuous integration](.github/workflows/checks.yml) |

## Scope and attribution

This independent, AI-assisted portfolio project uses public historical sales. All code and documentation were prepared for this example. The analysis excludes new products and has no inventory, unmet demand, margin or actual shortage-cost data. The figures measure a historical simulation and carry no claim of client savings or live deployment.

Data adapted from Daqing Chen (2012), [Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived files filter, combine and aggregate transactions and add forecast results. No customer identifiers are included.
