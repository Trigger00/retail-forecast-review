"""All calendar features refer to the target Monday. All sales features lag it."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingRegressor
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("mean4", "year_ago", "elastic", "xgb")
RANDOM_STATE = 412
MIN_HISTORY = 13


def load(directory: Path = ROOT / "data") -> pd.DataFrame:
    """Return a validated, regularly spaced week by SKU matrix."""
    audit = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
    path = directory / "weekly.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != audit["panel_sha256"]:
        raise ValueError("Panel checksum failed. Rebuild from source.")
    long = pd.read_csv(path, dtype={"sku": str}, parse_dates=["week"])
    panel = validate(long, audit["missing_weeks"])
    if panel.shape != (audit["weeks"], audit["skus"]):
        raise ValueError("Unexpected dimensions")
    return panel


def validate(long: pd.DataFrame, missing_weeks: list[str]) -> pd.DataFrame:
    keys = ["week", "sku"]
    if long[keys].isna().any().any() or long.duplicated(keys).any():
        raise ValueError("Missing or duplicate business key")
    panel = long.pivot(index="week", columns="sku", values="units").sort_index()
    if panel.empty or panel.size != len(long):
        raise ValueError("Incomplete panel")
    if not panel.index.equals(pd.date_range(panel.index.min(), panel.index.max(), freq="W-MON")):
        raise ValueError("Missing or invalid calendar week")
    expected = panel.index.isin(pd.to_datetime(missing_weeks))
    if set(pd.to_datetime(missing_weeks)) != set(panel.index[expected]):
        raise ValueError("Missing declared gap")
    if panel.loc[~expected].isna().any().any() or panel.loc[expected].notna().any().any():
        raise ValueError("Unexpected missing or observed units")
    values = panel.to_numpy(dtype=float)
    known = values[~expected]
    if not np.isfinite(known).all() or (known < 0).any() or (known % 1 != 0).any():
        raise ValueError("Sales must be finite non-negative integers")
    return panel


def features(panel: pd.DataFrame) -> pd.DataFrame:
    """Causal transformations shared across all forecast origins, including scoring."""
    lag = panel.shift(1)
    calendar = panel.index.isocalendar().week.to_numpy(dtype=float) * (2 * np.pi / 52.18)
    series = {
        "lag1": lag,
        "lag2": panel.shift(2),
        "lag4": panel.shift(4),
        "lag52": panel.shift(52),
    }
    for window in (4, 8, 13, 26):
        box = lag.rolling(window, min_periods=1)
        series[f"mean{window}"] = box.mean()
        series[f"median{window}"] = box.median()
        series[f"std{window}"] = box.std(ddof=0)
    series["active13"] = (
        lag.gt(0).where(lag.notna()).astype(float).rolling(13, min_periods=1).mean()
    )
    series["mean_year_ago"] = panel.shift(52).rolling(4, min_periods=1).mean()
    out = pd.DataFrame({key: val.stack(future_stack=True) for key, val in series.items()})
    out["season_sin"] = np.repeat(np.sin(calendar), panel.shape[1])
    out["season_cos"] = np.repeat(np.cos(calendar), panel.shape[1])
    out["year_present"] = out["lag52"].notna().astype(float)
    out["actual"] = panel.stack(future_stack=True)
    return out.loc[panel.index[MIN_HISTORY] :].copy()


def predict(frame: pd.DataFrame, target: pd.Timestamp) -> pd.DataFrame:
    """Train on observed labels strictly before target. Never use its label as input."""
    dates = frame.index.get_level_values("week")
    past = frame.loc[(dates < target) & frame.actual.notna()]
    now = frame.xs(target, level="week")
    if past.empty or now.mean4.isna().any():
        raise ValueError("Insufficient history for scoring")
    x = past.drop(columns="actual").fillna(-1)
    test = now.drop(columns="actual").fillna(-1)
    y = past["actual"]
    # Linear model in log space limits the influence of bulk purchases.
    # Standardization is fit independently inside each bootstrap sample.
    base = make_pipeline(StandardScaler(), ElasticNet(alpha=0.025, l1_ratio=0.25, max_iter=3000))
    ensemble = BaggingRegressor(
        estimator=base,
        n_estimators=8,
        random_state=RANDOM_STATE,
        bootstrap=True,
        max_samples=0.85,
        n_jobs=1,
    )

    def log_columns(table):
        return table.apply(
            lambda v: v if v.name.startswith("season_") else np.log1p(v.clip(lower=0))
        )

    ensemble.fit(log_columns(x), np.log1p(y))
    # Absolute error aligns the tree objective with the numerator of WAPE.
    tree = XGBRegressor(
        objective="reg:absoluteerror",
        n_estimators=100,
        max_depth=5,
        learning_rate=0.07,
        min_child_weight=25,
        tree_method="hist",
        subsample=0.85,
        colsample_bytree=0.9,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    tree.fit(x, y)
    return pd.DataFrame(
        {
            "mean4": now.mean4,
            "year_ago": now.lag52.fillna(now.mean4),
            "elastic": np.expm1(ensemble.predict(log_columns(test))).clip(min=0),
            "xgb": tree.predict(test).astype(float).clip(min=0),
        },
        index=now.index,
    ).round(4)
