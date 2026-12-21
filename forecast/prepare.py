"""Build the compact UK sales panel from both worksheets of UCI Online Retail II."""

import argparse
import json
import urllib.request
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

DIRECTORY = Path(__file__).resolve().parents[1] / "data"
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ARCHIVE_SHA = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
CUT = pd.Timestamp("2010-12-01")
FIRST = pd.Timestamp("2009-12-07")
END = pd.Timestamp("2011-12-05")
FREEZE = END - pd.Timedelta(weeks=24)
SIZE = 300


def join_years(first: pd.DataFrame, second: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One source per invoice date. Check overlap including row multiplicity."""
    a = first[first.InvoiceDate >= CUT]
    b = second[second.InvoiceDate <= first.InvoiceDate.max()]
    fields = ["Invoice", "StockCode", "InvoiceDate", "Quantity", "Price", "Country"]
    if not len(a) or not a.value_counts(subset=fields, dropna=False).sort_index().equals(
        b.value_counts(subset=fields, dropna=False).sort_index()
    ):
        raise ValueError("Worksheet overlap changed. Review the source boundary.")
    if second.InvoiceDate.min().normalize() != CUT:
        raise ValueError("Unexpected start of second worksheet")
    combined = pd.concat([first[first.InvoiceDate < CUT], second], ignore_index=True)
    return combined, {
        "input_rows": len(first) + len(second),
        "overlap_rows": len(a),
        "after_stitch": len(combined),
    }


def eligible(rows: pd.DataFrame) -> pd.Series:
    return (
        rows.Country.eq("United Kingdom")
        & rows.Invoice.str.fullmatch(r"[0-9]+", na=False)
        & rows.StockCode.str.fullmatch(r"[0-9]{5}[A-Za-z]?", na=False)
        & rows.Price.gt(0)
        & rows.Quantity.gt(0)
        & rows.InvoiceDate.ge(FIRST)
        & rows.InvoiceDate.lt(END)
    )


def weekly_panel(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    lines = rows.loc[eligible(rows), ["StockCode", "Quantity", "InvoiceDate"]].copy()
    lines["week"] = lines.InvoiceDate.dt.to_period("W-SUN").dt.start_time
    # Preserve source case. Do not merge product identifiers merely because they look similar.
    table = lines.groupby(["week", "StockCode"]).Quantity.sum().unstack(fill_value=0)
    weeks = pd.date_range(FIRST, END, freq="W-MON", inclusive="left")
    # Keep calendar distance correct. An entirely absent week is unknown for every SKU.
    missing = weeks.difference(table.index)
    if list(missing.strftime("%Y-%m-%d")) != ["2009-12-28", "2010-12-27"]:
        raise ValueError("Unexpected gaps in the transaction calendar")
    table = table.reindex(weeks).rename_axis("week").astype("Int64")
    # Freeze the cohort before the first validation period. Reduce one-time bulk spikes
    # in selection by ranking by weeks with sales, then historical volume, then SKU.
    past = table.loc[table.index < FREEZE]
    ranks = pd.DataFrame({"active": past.gt(0).sum(), "units": past.sum()})
    chosen = (
        ranks.reset_index()
        .sort_values(["active", "units", "StockCode"], ascending=[False, False, True])
        .head(SIZE)
    )
    selected = table[chosen.StockCode].copy()
    panel = selected.rename_axis(columns="sku").stack(future_stack=True).rename("units")
    panel = panel.reset_index().sort_values(["week", "sku"]).reset_index(drop=True)
    return panel, {
        "eligible_rows": len(lines),
        "weekly_total_skus": len(table.columns),
        "freeze": str(FREEZE.date()),
        "weeks": len(weeks),
        "skus": len(chosen),
        "min_pre_freeze_active_weeks": int(chosen.active.min()),
        "panel_rows": len(panel),
        "missing_weeks": list(missing.strftime("%Y-%m-%d")),
        "unknown_cells": int(panel.units.isna().sum()),
        "zero_sales_cells": int((panel.units == 0).sum()),
        "units": int(panel.units.sum()),
    }


def rebuild(content: bytes, folder: Path) -> None:
    digest = sha256(content).hexdigest()
    if digest != ARCHIVE_SHA:
        raise ValueError("Source checksum differs. Review the new release before using it.")
    with ZipFile(BytesIO(content)) as source:
        book = BytesIO(source.read("online_retail_II.xlsx"))
    sheets = pd.read_excel(
        book,
        sheet_name=[0, 1],
        engine="calamine",
        dtype={"Invoice": str, "StockCode": str},
        usecols=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Country"],
    )
    rows, audit = join_years(sheets[0], sheets[1])
    panel, details = weekly_panel(rows)
    folder.mkdir(exist_ok=True, parents=True)
    dst = folder / "weekly.csv"
    panel.to_csv(dst, index=False, lineterminator="\n")
    manifest = {
        "source": URL,
        "archive_sha256": digest,
        **audit,
        **details,
        "panel_sha256": sha256(dst.read_bytes()).hexdigest(),
    }
    payload = json.dumps(manifest, indent=2) + "\n"
    (folder / "audit.json").write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, help="Existing UCI archive. Omit to download.")
    parser.add_argument("--out", type=Path, default=DIRECTORY)
    opt = parser.parse_args()
    if opt.zip:
        archive = opt.zip.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=120) as response:
            archive = response.read()
    rebuild(archive, opt.out)
