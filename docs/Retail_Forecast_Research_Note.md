# Model selection under unequal penalties for retail forecast errors

Luis Bernabel Lozano  ·  Applied research note  ·  December 2026

**Abstract.** Across 300 products, bagged Elastic Net reduced weighted absolute percentage error (WAPE) from 63.31% to 56.96% relative to a four-week mean. It beat the mean in nine of twelve test weeks. When each unit forecast below actual sales carried twice the penalty of a unit forecast above, Elastic Net won only three weeks and incurred 6.80% more loss overall. The result depends on the assumed penalties and the weeks sampled.

## 1    Forecast design

Every Monday the models predict one week of UK unit sales. The 104-week panel comes from Online Retail II [1]. Ranking products by active weeks and then volume before validation favors established items. Two weeks without records are missing for all products. Individual gaps in observed weeks count as zero sales.

Each weekly fit uses only previously observed sales [2]. Baselines use the preceding four weeks or the same week a year earlier. The learned models share lags, rolling summaries and calendar features. Elastic Net averages eight fits to log(1 + sales). XGBoost fits 100 trees using absolute error.

## 2    Selection before testing

Validation WAPE selects one baseline and one learned model. WAPE divides total absolute error by total sales. This keeps the five products with no test sales in the calculation, even though each has an undefined individual percentage error. Validation covers twelve weeks starting June 20, 2011. The next twelve weeks, beginning September 12, contain 3,600 product-week forecasts and 361,077 units sold.

**Table 1.** Forecast scores by period. Loss assigns two points per unit below actual sales and one point per unit above. The selected pair is the four-week mean and bagged Elastic Net.

| Forecast | Validation WAPE | Test WAPE | Validation loss | Test loss |
| :--- |  ---: | ---: | ---: | ---: |
| Four-week mean | 66.90% | 63.31% | 279,246 | 357,163 |
| Same week last year | 101.63% | 98.32% | 382,283 | 463,085 |
| Bagged Elastic Net | 57.47% | 56.96% | 289,549 | 381,446 |
| XGBoost | 58.15% | 55.67% | 276,320 | 353,643 |

XGBoost had the lowest validation loss under the double penalty. The original rule selected Elastic Net by WAPE. Adopting a new rule after seeing the test results would require a fresh evaluation period.

## 3    Why the ranking changes

A forecast can miss in two ways, by being too high or too low. Under the double penalty, each unit too high costs 1 point and each unit too low costs 2.

For example, suppose actual sales are 100 units. A forecast of 130 costs 30 points. A forecast of 70 costs 60 points, although both miss by 30 units.

Over the twelve test weeks, the two forecasts missed as follows.

| | Four-week mean | Elastic Net |
| :--- | ---: | ---: |
| Units too high | 100,007 | 29,889 |
| Units too low | 128,578 | 175,778 |
| Points if both count once | 228,585 | 205,668 |
| Points if too low counts double | 357,163 | 381,446 |

Fewer points is better. Elastic Net has less error in total, but more of the kind that costs double.

Compared with the mean, Elastic Net has 70,118 fewer units too high and 47,200 more units too low. If *r* is the cost of one unit too low, relative to one unit too high, then:

**Elastic Net’s extra points = −70,118 + 47,200 × *r***

- When *r* = 1, the result is −22,917, so Elastic Net is better.
- When *r* is about 1.49, the two forecasts break even.
- When *r* = 2, the result is +24,283, so the mean is better. Elastic Net’s loss is 6.80% higher.

### Week by week

Each figure below is Elastic Net’s points minus the mean’s points. A negative number favors Elastic Net, and a positive number favors the mean.

| Week beginning | Equal penalties | Double penalty |
| :--- | ---: | ---: |
| 2011-09-12 | +1,053 | +5,349 |
| 2011-09-19 | −486 | +2,806 |
| 2011-09-26 | −2,678 | +130 |
| 2011-10-03 | −2,134 | +1,432 |
| 2011-10-10 | −3,641 | +415 |
| 2011-10-17 | −6,733 | −4,200 |
| 2011-10-24 | −4,841 | −1,837 |
| 2011-10-31 | −4,726 | −1,627 |
| 2011-11-07 | −74 | +3,657 |
| 2011-11-14 | +1,904 | +7,478 |
| 2011-11-21 | −1,093 | +3,997 |
| 2011-11-28 | +531 | +6,683 |

*Each week includes 300 products. Values are rounded to whole points after summation.*

Elastic Net wins nine weeks with equal penalties but only three with the double penalty: those beginning October 17, 24 and 31. In the week of November 7, a 74-point advantage becomes a 3,657-point disadvantage.

### One product with a large effect

Product 22197 accounts for 10,106 of the 24,283 extra points, or 41.6%.

In the final week it sold 3,163 units. The mean predicted 2,708.5 and Elastic Net predicted only 1,301.4. That difference added 2,814 points to the week’s gap.

The product does not explain the whole result. Without it, Elastic Net is still 14,178 points behind over the twelve weeks.

## 4    Sensitivity to the twelve test weeks

Dropping each week in turn from scoring, while keeping the forecasts fixed, leaves the increase in weighted loss between 5.12% and 8.51%. The smallest increase occurs when the week of November 14 is left out. The four-week mean wins all twelve of these comparisons.

A second check allows several weeks to recur together. Each draw samples complete weeks in consecutive blocks, wrapping from the last week back to the first. Both forecasts use the same sampled weeks, with all 300 products kept together. The ratios are recalculated for each of 4,000 draws per block length.

**Table 2.** Central 95% of the paired resamples. Positive WAPE gains favor Elastic Net. Positive loss changes favor the four-week mean. The two-week blocks follow the repository’s original WAPE check.

| Block length | WAPE gain (percentage points) | Change in double-penalty loss |
| :--- |  ---: | ---: |
| 1 week | +1.74 to +12.19 | +0.17% to +13.44% |
| 2 weeks | +0.41 to +13.76 | −1.65% to +15.47% |
| 3 weeks | +0.08 to +14.69 | −2.42% to +16.44% |

The two-week range for loss runs from a 1.65% improvement to a 15.47% deterioration. Omitting one week and resampling blocks answer different questions. Removing one week never reverses the ranking here. Giving some runs of weeks more weight can reverse it. These ranges describe sensitivity within a short series and cannot establish a future cost advantage.

## 5    Release decision

Keep the four-week mean for this comparison. The release rule requires the lower end of the two-week resampling range for WAPE gain to exceed zero, with no increase in observed double-penalty loss. Elastic Net meets the first condition and fails the second.

The sales records cannot reveal unmet demand, margins or stockouts. A forecast below sales does not establish a stockout. One retailer’s twelve test weeks cover little of the annual sales cycle.

For the next trial, agree on the relative penalties with planners before fitting models [3]. Compare XGBoost, the mean and a model trained for that loss. Select on validation using the same penalties that will govern release, then test once on untouched weeks.

### Data, methods and reproducibility

[1] D. Chen (2012). [Online Retail II](https://doi.org/10.24432/C5CG6D). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project filters UK sales, reconciles overlapping records and aggregates weekly units by product.

[2] R. J. Hyndman and G. Athanasopoulos. [Forecasting: Principles and Practice](https://otexts.com/fpp3/tscv.html), 3rd ed., §5.10. Rolling origins.

[3] T. Gneiting (2010). [Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902), arXiv 0912.0902v2.

[Retail Forecast Review](https://github.com/Trigger00/retail-forecast-review/tree/7212a49559bfe54562aff1b2ea7e2faca895e697) at `7212a49` · [model code](https://github.com/Trigger00/retail-forecast-review/blob/7212a49559bfe54562aff1b2ea7e2faca895e697/forecast/models.py) · [selection rule](https://github.com/Trigger00/retail-forecast-review/blob/7212a49559bfe54562aff1b2ea7e2faca895e697/forecast/evaluate.py) · [predictions](https://github.com/Trigger00/retail-forecast-review/blob/7212a49559bfe54562aff1b2ea7e2faca895e697/results/predictions.csv). The companion script [`analysis/weekly_loss.py`](../analysis/weekly_loss.py) reproduces the sensitivity checks with seed 551. AI assisted with the analysis and writing.
