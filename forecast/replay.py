"""Simulate a late sales correction and preserve both forecast vintages atomically."""

import json
import sqlite3
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import pandas as pd

from .models import NAMES, ROOT, load
from .score import next_week

SCHEMA = """
CREATE TABLE IF NOT EXISTS versions(
    run_id TEXT PRIMARY KEY, target TEXT NOT NULL, source_digest TEXT NOT NULL,
    output_digest TEXT NOT NULL, parent TEXT REFERENCES versions(run_id)
);
CREATE TABLE IF NOT EXISTS predictions(
    run_id TEXT REFERENCES versions(run_id), sku TEXT, mean4 REAL NOT NULL,
    year_ago REAL NOT NULL, elastic REAL NOT NULL, xgb REAL NOT NULL,
    PRIMARY KEY(run_id, sku)
);
CREATE TABLE IF NOT EXISTS active(
    target TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES versions(run_id)
);
"""


def digest(frame):
    return sha256(frame.to_csv(lineterminator="\n").encode()).hexdigest()


def publish(db, history, scores, expected_parent=None):
    """Insert one full batch. A retry can never reactivate a superseded batch."""
    expected = history.index[-1] + pd.Timedelta(days=7)
    cols = list(NAMES)
    if (
        not scores.index.equals(history.columns)
        or scores.empty
        or scores.index.has_duplicates
        or not scores.week.eq(expected).all()
        or not scores.last_observation.eq(history.index[-1]).all()
        or not ((scores[cols] >= 0) & (scores[cols] < float("inf"))).all().all()
    ):
        raise ValueError("Incomplete or misaligned batch")
    target = str(expected.date())
    source, output = digest(history), digest(scores)
    run = sha256(f"{target}/{source}/{output}".encode()).hexdigest()
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM versions WHERE run_id=?", (run,)).fetchone():
            return run, False
        current = db.execute("SELECT run_id FROM active WHERE target=?", (target,)).fetchone()
        if (current[0] if current else None) != expected_parent:
            raise ValueError("Stale parent. Refresh the active version before publishing.")
        db.execute(
            "INSERT INTO versions VALUES (?,?,?,?,?)",
            (run, target, source, output, expected_parent),
        )
        db.executemany(
            "INSERT INTO predictions VALUES (?,?,?,?,?,?)",
            ((run, *r) for r in scores[cols].itertuples(name=None)),
        )
        db.execute(
            """INSERT INTO active VALUES (?,?)
                   ON CONFLICT(target) DO UPDATE SET run_id=excluded.run_id""",
            (target, run),
        )
    return run, True


def connect(path):
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    return db


def exercise(folder: Path):
    folder.mkdir(exist_ok=True, parents=True)
    original = load()
    sku = original.iloc[-1].idxmax()
    late = int(original.iloc[-1][sku] // 2)
    early = original.copy()
    early.loc[early.index[-1], sku] -= late
    before = None
    with closing(connect(folder / "runs.sqlite")) as db:
        for key, history in (("partial", early), ("corrected", original)):
            path = folder / f"{key}_panel.csv"
            history.stack(future_stack=True).rename("units").reset_index().to_csv(
                path, index=False
            )
            batch = next_week(path, folder / f"{key}_scores.csv")
            if key == "partial":
                before = batch
                old, _ = publish(db, early, before)
            else:
                after = batch
                new, _ = publish(db, original, after, expected_parent=old)
        again, inserted = publish(db, early, before)
        active = db.execute(
            "SELECT run_id FROM active WHERE target=?", (str(after.week.iloc[0].date()),)
        ).fetchone()[0]
        if again != old or inserted or active != new or new == old:
            raise RuntimeError("Replay invariant failed")
        changed = db.execute(
            """SELECT SUM(a.mean4<>b.mean4),SUM(a.year_ago<>b.year_ago),
                SUM(a.elastic<>b.elastic),SUM(a.xgb<>b.xgb)
                FROM predictions a JOIN predictions b USING(sku)
                WHERE a.run_id=? AND b.run_id=?""",
            (old, new),
        ).fetchone()
    return {
        "scenario": "Simulated delay in one product's final observed week",
        "input_week": str(original.index[-1].date()),
        "sku": sku,
        "units_withheld": late,
        "target_week": str(after.week.iloc[0].date()),
        "products": len(after),
        "changed_predictions": dict(zip(NAMES, changed, strict=True)),
        "elastic_delta_at_corrected_sku": round(
            float(after.at[sku, "elastic"] - before.at[sku, "elastic"]), 4
        ),
        "elastic_changes_at_least_one_unit": int(
            (abs(after.elastic - before.elastic) >= 1).sum()
        ),
        "superseded_retry_inserted": inserted,
        "corrected_version_still_active": active == new,
    }


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "build/replay")
    opts = cli.parse_args()
    summary = json.dumps(exercise(opts.out), indent=2)
    (opts.out / "replay.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
