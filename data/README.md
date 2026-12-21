# Data provenance

Daqing Chen (2012), [Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository. Source and derived data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project changes the data through filtering, overlap reconciliation, weekly aggregation, cohort selection and modeling. The author and UCI have no involvement in the evaluation.

## Rebuild from source

Run from the repository root. The first command fetches the public UCI ZIP. The alternative uses a local copy. Both write into a separate directory. Reading the full Excel file takes more memory than running the backtest.

```sh
python -m forecast.prepare --out build/rebuild
# Alternatively
python -m forecast.prepare --zip /path/to/online_retail_II.zip --out build/rebuild
python -c "from pathlib import Path; from forecast.models import load; assert load().equals(load(Path('build/rebuild')))"
```

The [manifest](audit.json) records the source URL, source and panel checksums, row counts and calendar gaps. An unexpected source archive or a change in the overlap causes preparation to stop for inspection.

| Step | Count | Decision |
| --- | ---: | --- |
| Read both Excel worksheets | 1,067,371 rows | Keep six transaction fields. Drop customer identity and free text. |
| Reconcile overlap | 22,523 rows | Compare counts of each combination of invoice, code, date and time, quantity, price and country. Use the second sheet from 1 December 2010 onward. |
| Combine | 1,044,848 rows | Retain repeated rows within the chosen sheet. There is no reliable invoice-line identifier to distinguish legitimate repetitions. |
| Filter | 904,109 rows | UK sales, positive quantity and price, numeric invoice, five-digit product code with optional letter, complete calendar weeks only. |
| Aggregate | 4,826 product codes | Case-sensitive SKU and week beginning Monday. |
| Freeze cohort | 300 products | Use history before 20 June 2011. Rank by weeks with sales, total units and then SKU for ties. |
| Export | 31,200 rows | 104 weeks × 300 products. There are 898 recorded zero-sales cells and 600 unknown cells. |

The first and last partial weeks are excluded. Two weeks have no transactions in the source, starting 28 December 2009 and 27 December 2010. Their cause is unknown. Rows are present with blank units so calendar lags keep the right dates. A product with no eligible sales in an otherwise covered week gets zero units. This convention cannot distinguish no demand from a stockout or a product being unavailable.

The cohort intentionally favors stable items. The minimum activity among selected items was 74 weeks before validation. Results do not describe the full catalog.
