"""Batch interface. Estimate the week immediately after the last input Monday."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from .models import ROOT, features, predict, validate


def next_week(source: Path, output: Path) -> pd.DataFrame:
    rows = pd.read_csv(source, dtype={"sku": str}, parse_dates=["week"])
    # Fully empty weeks must be explicitly declared by the caller in the input file
    # as a complete panel of blanks. Partial missing weeks always fail validation.
    missing = rows.groupby("week").units.count()
    panel = validate(rows, list(missing[missing == 0].index.strftime("%Y-%m-%d")))
    if len(panel) < 53 or panel.iloc[-1].isna().any():
        raise ValueError("Expected at least 53 weeks ending with an observed week")
    target = panel.index[-1] + pd.Timedelta(days=7)
    panel.loc[target] = float("nan")
    scores = predict(features(panel), target)
    scores.insert(0, "week", target)
    scores.insert(1, "last_observation", target - pd.Timedelta(days=7))
    output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output, lineterminator="\n")
    return scores


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=ROOT / "data/weekly.csv")
    cli.add_argument("--out", type=Path, default=ROOT / "build/next_week.csv")
    opts = cli.parse_args()
    if opts.input.resolve() == opts.out.resolve():
        cli.error("Choose an output separate from the input")
    values = next_week(opts.input, opts.out)
    print(f"Wrote {len(values)} forecasts for {values.week.iloc[0].date()} to {opts.out}")
