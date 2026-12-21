"""Compare fixed models, freeze selection on validation and report on later weeks."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from .models import NAMES, ROOT, features, load, predict

VALID_START = pd.Timestamp("2011-06-20")
TEST_START = pd.Timestamp("2011-09-12")
END = pd.Timestamp("2011-12-05")
BASELINES = NAMES[:2]
CANDIDATES = NAMES[2:]


def metrics(sample: pd.DataFrame, model: str) -> dict:
    actual = sample.actual.to_numpy(float)
    pred = sample[model].to_numpy(float)
    if (
        not np.isfinite(actual).all()
        or not np.isfinite(pred).all()
        or actual.sum() <= 0
        or (actual < 0).any()
        or (pred < 0).any()
    ):
        raise ValueError("Scores require valid predictions and positive total sales")
    diff = pred - actual
    over = np.maximum(diff, 0).sum()
    under = np.maximum(-diff, 0).sum()
    return {
        "wape": 100 * np.abs(diff).sum() / actual.sum(),
        "mae": np.abs(diff).mean(),
        "bias": 100 * diff.sum() / actual.sum(),
        "over": over,
        "under": under,
        "loss_2_to_1": 2 * under + over,
    }


def score_all(sample):
    return {m: metrics(sample, m) for m in NAMES}


def select(validation: pd.DataFrame) -> tuple[str, str]:
    if (
        validation.empty
        or validation.week.max() >= TEST_START
        or validation.week.min() < VALID_START
    ):
        raise ValueError("Selection accepts validation dates only")
    scores = score_all(validation)

    def best(models):
        return min(models, key=lambda m: scores[m]["wape"])

    return best(BASELINES), best(CANDIDATES)


def compare(test: pd.DataFrame, baseline: str, challenger: str) -> dict:
    report = score_all(test)
    paired = []
    for _, fold in test.groupby("week"):
        error = [np.abs(fold[m] - fold.actual).sum() for m in (baseline, challenger)]
        paired.append([*error, fold.actual.sum()])
    # Paired two-week circular block bootstrap. Recompute the ratio per sample.
    a = np.asarray(paired)
    n = len(a)
    if n < 4 or n % 2:
        raise ValueError("Use an even evaluation horizon with at least four weeks")
    rng = np.random.default_rng(551)
    starts = rng.integers(0, n, (4000, n // 2))
    sums = (a[starts] + a[(starts + 1) % n]).sum(axis=1)
    if (sums[:, 2] == 0).any():
        raise ValueError("Cannot estimate a WAPE range without volume")
    diffs = 100 * (sums[:, 0] - sums[:, 1]) / sums[:, 2]
    low, high = np.percentile(diffs, [2.5, 97.5])
    ref, challenger_scores = report[baseline], report[challenger]
    gain = ref["wape"] - challenger_scores["wape"]
    reasons = []
    if low <= 0:
        reasons.append("The lower end of the paired WAPE improvement range is at or below zero.")
    if challenger_scores["loss_2_to_1"] > ref["loss_2_to_1"]:
        reasons.append("The challenger increases the 2:1 shortage-weighted loss.")
    return {
        "wape_gain_pp": gain,
        "paired_range_pp": [low, high],
        "weeks_won": int((a[:, 0] > a[:, 1]).sum()),
        "weeks": n,
        "recommendation": "retain_baseline" if reasons else "review_challenger",
        "reasons": reasons,
    }


def roll(panel: pd.DataFrame, output: Path) -> dict:
    table = features(panel)
    history = []
    for week in pd.date_range(VALID_START, END, freq="W-MON", inclusive="left"):
        values = predict(table, week)
        values["week"] = week
        values["actual"] = panel.loc[week]
        values["split"] = "validation" if week < TEST_START else "test"
        history.append(values.reset_index())
    rows = pd.concat(history, ignore_index=True)
    validation = rows[rows.split == "validation"]
    test = rows[rows.split == "test"]
    baseline, challenger = select(validation)
    result = {
        "baseline": baseline,
        "challenger": challenger,
        "validation": score_all(validation),
        "test": score_all(test),
        "comparison": compare(test, baseline, challenger),
        "test_rows": len(test),
        "test_units": int(test.actual.sum()),
    }
    output.mkdir(exist_ok=True, parents=True)
    rows.to_csv(output / "predictions.csv", index=False, lineterminator="\n")
    text = json.dumps(result, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(text + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "results")
    opt = cli.parse_args()
    print(json.dumps(roll(load(), opt.out), indent=2))
