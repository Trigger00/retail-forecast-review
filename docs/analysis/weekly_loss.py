"""Rescore the published forecasts without refitting. Run from retail-forecast-review.

    python analysis/weekly_loss.py

Python 3.12 with the project's NumPy and pandas versions. All inputs are local.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("mean4", "year_ago", "elastic", "xgb")


def totals(rows):
    scores = {}
    volume = float(rows.actual.sum())
    for m in MODELS:
        d = rows[m] - rows.actual
        over, under = float(d.clip(lower=0).sum()), float((-d).clip(lower=0).sum())
        scores[m] = dict(over=over, under=under, loss_2_to_1=over + 2 * under,
                         wape=100 * (over + under) / volume if volume else None)
    return scores


def delta(s, model, penalty):
    def loss(k):
        return s[k]["over"] + penalty * s[k]["under"]
    return loss(model) - loss("mean4")


def paired_draws(rows, length):
    """Resample complete weeks in circular blocks, sharing indices across models."""
    n = len(rows)
    assert n % length == 0
    starts = np.random.default_rng(551).integers(0, n, (4000, n // length))
    return sum(rows[(starts + j) % n] for j in range(length)).sum(axis=1)


def compare():
    frame = pd.read_csv(ROOT / "results/predictions.csv", dtype={"sku": str})
    published = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    assert not frame.duplicated(["sku", "week"]).any()
    assert set(frame.split) == {"validation", "test"}
    assert frame.loc[frame.split == "validation", "week"].max() < "2011-09-12"
    assert np.isfinite(frame[["actual", *MODELS]].to_numpy()).all()
    scores = {}
    for split in ("validation", "test"):
        sample = frame.loc[frame.split == split]
        assert len(sample) == 3600 and sample.sku.nunique() == 300
        scores[split] = totals(sample)
        for model, stats in scores[split].items():
            for field, value in stats.items():
                np.testing.assert_allclose(value, published[split][model][field], rtol=1e-10)
    test = frame[frame.split == "test"]
    assert test.actual.sum() == 361077 and test.week.nunique() == 12
    by_week, records = [], []
    for date, f in test.groupby("week", sort=True):
        assert len(f) == 300
        s = totals(f)
        d1, d2 = (delta(s, "elastic", r) for r in [1, 2])
        by_week.append([date, d1, d2])
        records.append([f.actual.sum(), d1, d2, s["mean4"]["loss_2_to_1"]])
    base, candidate = scores["test"]["mean4"], scores["test"]["elastic"]
    crossover = (base["over"] - candidate["over"]) / (candidate["under"] - base["under"])
    rows = np.array(records)
    weekly_wins = (rows[:, 1:3] < 0).sum(axis=0).tolist()
    assert weekly_wins == [9, 3]
    # Remove one week from the scoring set only. The stored forecasts are unchanged.
    omitted = rows.sum(axis=0) - rows
    leave_one_out = 100 * omitted[:, 2] / omitted[:, 3]
    sensitivity = {}
    for k in (1, 2, 3):
        volume, d1, d2, mean_loss = paired_draws(rows, k).T
        sensitivity[str(k)] = {
            "wape_gain_pp": np.percentile(-100 * d1 / volume, [2.5, 97.5]).tolist(),
            "loss_change_pct": np.percentile(100 * d2 / mean_loss, [2.5, 97.5]).tolist(),
        }
    np.testing.assert_allclose(sensitivity["2"]["wape_gain_pp"],
                               published["comparison"]["paired_range_pp"])
    contributions = {sku: delta(totals(f), "elastic", 2) for sku, f in test.groupby("sku")}
    largest = max(contributions, key=contributions.get)
    loss_gap = delta(scores["test"], "elastic", 2)
    assert abs(sum(contributions.values()) - loss_gap) < 1e-6
    quiet = int((test.groupby("sku").actual.sum() == 0).sum())
    last = test[(test.week == test.week.max()) & (test.sku == largest)]
    assert len(last) == 1 and quiet == 5
    return {
        "zero_volume_test_products": quiet,
        "largest_contributor_last_week": {
            "week": test.week.max(), "sku": largest,
            "sales": float(last.actual.iloc[0]), "mean4": float(last.mean4.iloc[0]),
            "elastic": float(last.elastic.iloc[0]), "loss_difference": delta(totals(last), "elastic", 2),
        },
        "scores": scores, "break_even": crossover, "wins_equal_and_double": weekly_wins,
        "week_start_and_deltas": by_week, "relative_loss_change_pct": 100 * loss_gap / base["loss_2_to_1"],
        "omitting_one_week_pct": [float(leave_one_out.min()), float(leave_one_out.max())],
        "paired_block_ranges": sensitivity,
        "largest_positive_contributor": {"sku": largest, "points": contributions[largest],
                                         "share_of_net_gap_pct": 100 * contributions[largest] / loss_gap,
                                         "gap_without_sku": loss_gap - contributions[largest]},
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so all assertions execute.")
    print(json.dumps(compare(), indent=2))
