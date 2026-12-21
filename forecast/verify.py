"""Independently verify saved scores using the SQLite aggregation."""

import json
import sqlite3
from contextlib import closing
from math import isclose
from pathlib import Path

import pandas as pd

from .evaluate import END, TEST_START, VALID_START, select
from .models import NAMES, ROOT, load


def verify(folder: Path = ROOT / "results") -> None:
    payload = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    with closing(sqlite3.connect(":memory:")) as db:
        df = pd.read_csv(folder / "predictions.csv", dtype={"sku": str})
        dates = pd.to_datetime(df.week)
        expected = load().loc[VALID_START : END - pd.Timedelta(days=7)]
        observed = df.assign(week=dates).pivot(index="week", columns="sku", values="actual")
        if (
            not observed.equals(expected.astype(float))
            or not dates.lt(TEST_START).equals(df.split.eq("validation"))
            or not dates.ge(TEST_START).equals(df.split.eq("test"))
        ):
            raise ValueError("Invalid splits or actuals")
        pair = select(df.assign(week=dates).loc[df.split.eq("validation")])
        if pair != (payload["baseline"], payload["challenger"]):
            raise ValueError("Selected models differ from validation")
        forecasts = df[list(NAMES)]
        if not ((forecasts >= 0) & (forecasts < float("inf"))).all().all():
            raise ValueError("Invalid prediction")
        df.to_sql("forecasts", db, index=False)
        rows = db.execute((ROOT / "sql/scorecard.sql").read_text()).fetchall()
    if len(rows) != 4 or df.duplicated(["sku", "week"]).any():
        raise ValueError("Unexpected models or repeated product-week")
    for name, count, volume, *scores in rows:
        if (count, volume) != (payload["test_rows"], payload["test_units"]):
            raise ValueError("Wrong holdout volume")
        for stat, value in zip(("wape", "mae", "bias", "loss_2_to_1"), scores, strict=True):
            if not isclose(payload["test"][name][stat], value, rel_tol=1e-7):
                raise ValueError(f"{name} {stat} differs from SQL")
        print(name, count, "rows, WAPE", round(scores[0], 2))


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    verify(parser.parse_args().results)
