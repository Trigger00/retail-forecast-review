import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from forecast.evaluate import TEST_START, compare, metrics, select
from forecast.models import ROOT, features, load, predict, validate
from forecast.prepare import eligible, join_years
from forecast.score import next_week


class DataChecks(unittest.TestCase):
    def setUp(self):
        self.long = pd.DataFrame(
            {
                "sku": ["A", "B"] * 2,
                "week": pd.to_datetime(["2024-01-01"] * 2 + ["2024-01-08"] * 2),
                "units": [0, 5, 6, 42],
            }
        )

    def test_source_boundary_retains_real_duplicate_multiplicity(self):
        a = pd.DataFrame(
            dict(
                Invoice=["1", "2", "2"],
                StockCode=["13000"] * 3,
                Quantity=[3, 1, 1],
                InvoiceDate=pd.to_datetime(["2010-11-30", "2010-12-01", "2010-12-01"]),
                Country=["United Kingdom"] * 3,
                Price=[1.5] * 3,
            )
        )
        b = a.iloc[1:].copy()
        merged, audit = join_years(a, b)
        self.assertEqual(len(merged), 3)
        self.assertEqual(audit["overlap_rows"], 2)
        self.assertRaises(ValueError, join_years, a, b.iloc[1:])

    def test_filter_cancellations_non_products_and_returns(self):
        df = pd.DataFrame(
            dict(
                Invoice=["1", "C1", "3", "4", "5", "6"],
                StockCode=["12345B"] * 4 + ["POST", "12345"],
                Quantity=[1, 1, -2, 1, 1, 1],
                Price=[2, 2, 2, 0, 2, 2],
                Country=["United Kingdom"] * 5 + ["EIRE"],
                InvoiceDate=[pd.Timestamp("2011-04-01")] * 6,
            )
        )
        self.assertEqual(eligible(df).tolist(), [True, False, False, False, False, False])

    def test_duplicate_sku_week(self):
        self.assertRaises(ValueError, validate, pd.concat([self.long, self.long.iloc[:1]]), [])

    def test_equal_row_count_different_keys(self):
        bad = self.long.copy()
        bad.loc[3, "sku"] = "C"
        self.assertRaises(ValueError, validate, bad, [])

    def test_zero_and_unknown(self):
        df = self.long.copy()
        df.loc[2:, "units"] = np.nan
        view = validate(df, ["2024-01-08"])
        self.assertEqual(view.iloc[0, 0], 0)
        self.assertTrue(view.iloc[1].isna().all())
        self.assertRaises(ValueError, validate, df, [])

    def test_unannounced_gap(self):
        self.long.loc[2:, "week"] = pd.Timestamp("2024-01-15")
        self.assertRaises(ValueError, validate, self.long, [])

    def test_invalid_values(self):
        for bad in (-1, 0.5, np.inf):
            df = self.long.astype({"units": float})
            df.loc[0, "units"] = bad
            self.assertRaises(ValueError, validate, df, [])

    def test_snapshot_and_totals(self):
        audit = json.loads((ROOT / "data/audit.json").read_text())
        panel = load()
        self.assertEqual(panel.shape, (104, 300))
        self.assertEqual(int(panel.sum().sum()), audit["units"])
        self.assertEqual(panel.isna().sum().sum(), 600)


class ForecastChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = load()
        cls.rows = pd.read_csv(
            ROOT / "results/predictions.csv", dtype={"sku": str}, parse_dates=["week"]
        )
        cls.test = cls.rows[cls.rows.split == "test"]
        cls.valid = cls.rows[cls.rows.split == "validation"]

    def test_label_and_future_values_cannot_change_features(self):
        altered = self.panel.copy()
        altered.loc[TEST_START:] = 999999.0
        pd.testing.assert_frame_equal(
            features(self.panel).loc[:TEST_START].drop(columns="actual"),
            features(altered).loc[:TEST_START].drop(columns="actual"),
        )

    def test_truncated_history_serving_equals_backtest(self):
        source = self.panel.iloc[:92, :8].copy()
        with TemporaryDirectory() as temp:
            path = Path(temp) / "weeks.csv"
            source.stack(future_stack=True).rename("units").reset_index().to_csv(
                path, index=False
            )
            scored = next_week(path, Path(temp) / "out.csv")
        expected = predict(features(self.panel.iloc[:, :8]), TEST_START)
        pd.testing.assert_frame_equal(scored[expected.columns], expected)

    def test_selected_models_never_access_test_period(self):
        self.assertEqual(select(self.valid), ("mean4", "elastic"))
        self.assertRaises(ValueError, select, self.rows)

    def test_test_cardinality_and_labels(self):
        self.assertEqual(len(self.test), 3600)
        self.assertFalse(self.rows.duplicated(["week", "sku"]).any())
        labels = self.test.pivot(index="week", columns="sku", values="actual")
        np.testing.assert_array_equal(labels.values, self.panel.loc[TEST_START:].values)

    def test_weighted_error_is_ratio_of_sums(self):
        a = metrics(pd.DataFrame({"actual": [0, 20], "m": [3, 16]}), "m")
        self.assertAlmostEqual(a["wape"], 35)
        self.assertAlmostEqual(a["loss_2_to_1"], 11)

    def test_zero_total_is_undefined(self):
        self.assertRaises(ValueError, metrics, pd.DataFrame({"actual": [0], "m": [3]}), "m")

    def test_hold_even_when_error_falls(self):
        comp = compare(self.test, "mean4", "elastic")
        self.assertGreater(comp["wape_gain_pp"], 6)
        self.assertEqual(comp["weeks_won"], 9)
        self.assertEqual(comp["recommendation"], "retain_baseline")

    def test_consistent_improvement_can_pass(self):
        df = self.test.copy()
        df["elastic"] = df.actual
        self.assertEqual(compare(df, "mean4", "elastic")["recommendation"], "review_challenger")


if __name__ == "__main__":
    unittest.main()
