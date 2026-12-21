"""Create a standalone interactive review from local, held-out predictions."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

from .models import NAMES, ROOT


def build(folder: Path, destination: Path) -> None:
    with (folder / "predictions.csv").open(encoding="utf-8") as stream:
        rows = [
            [row["week"], row["sku"], float(row["actual"]), *[float(row[k]) for k in NAMES]]
            for row in csv.DictReader(stream)
            if row["split"] == "test"
        ]
    meta = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if meta["baseline"] != "mean4" or meta["challenger"] != "elastic":
        raise ValueError("Revisit the decision narrative for the newly selected pair")
    content = json.dumps(rows, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(template.replace("__ROWS__", content), encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/index.html")
    config = parser.parse_args()
    build(config.results, config.out)
