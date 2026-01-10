from __future__ import annotations
import pandas as pd
import numpy as np
import streamlit as st
from pathlib import Path

DEFAULT_PARQUET = Path("data/interim/routes_base_2metros.parquet")

@st.cache_data(show_spinner=False)
def load_data(path: str | Path = DEFAULT_PARQUET) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path.resolve()}")
    df = pd.read_parquet(path)
    return df

def _parse_zone_sequence(z: str) -> list[str]:
    if not isinstance(z, str) or not z.strip():
        return []
    s = z.strip()
    s = s.replace("[", "").replace("]", "").replace("'", "").replace('"', "")
    for sep in ["-", ">", "|", ";", " "]:
        s = s.replace(sep, ",")
    tokens = [t.strip() for t in s.split(",") if t.strip()]
    return tokens

@st.cache_data(show_spinner=False)
def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["service_time_per_stop"] = out["total_service_time"] / out["n_stops"].replace(0, np.nan)
    out["service_time_per_package"] = out["total_service_time"] / out["n_packages"].replace(0, np.nan)
    out["timewindow_share"] = out["packages_with_time_window"] / out["n_packages"].replace(0, np.nan)
    seq_tokens = out["zone_sequence"].apply(_parse_zone_sequence)

    out["zone_seq_len"] = seq_tokens.apply(len)
    out["unique_zones"] = seq_tokens.apply(lambda xs: len(set(xs)) if xs else 0)
    out["zone_changes"] = seq_tokens.apply(
        lambda xs: int(sum(1 for i in range(1, len(xs)) if xs[i] != xs[i-1])) if xs else 0
    )
    out["repeat_rate"] = seq_tokens.apply(
        lambda xs: (1.0 - (len(set(xs)) / len(xs))) if xs and len(xs) > 0 else 0.0
    )
    out["behaviour_complexity"] = (
        out["n_sequence_stops"].astype(float)
        + out["zone_changes"].astype(float)
        + out["unique_zones"].astype(float)
    )

    return out

def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    out = df.copy()
    for col, val in filters.items():
        if val is None:
            continue
        if isinstance(val, list):
            if len(val) > 0:
                out = out[out[col].isin(val)]
        else:
            if val != "All":
                out = out[out[col] == val]
    return out

def infer_columns(df: pd.DataFrame) -> dict:
    cols = df.columns.tolist()

    target = "route_score" if "route_score" in cols else None

    groups = [c for c in ["metro", "station_code"] if c in cols]
    ids = [c for c in ["route_id"] if c in cols]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in cols if c not in numeric_cols]


    for c in (groups + ids):
        if c in numeric_cols:
            numeric_cols.remove(c)
        if c in categorical_cols:
            categorical_cols.remove(c)

    if target and target in categorical_cols:
        categorical_cols.remove(target)

    return {
        "target": target,
        "groups": groups,
        "ids": ids,
        "numeric": numeric_cols,
        "categorical": categorical_cols,
    }
