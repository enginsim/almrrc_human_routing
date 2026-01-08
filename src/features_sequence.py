from __future__ import annotations
import math
from collections import Counter
import numpy as np
import pandas as pd

IN_PATH = "data/interim/routes_base_2metros.parquet"
OUT_PATH = "data/processed/model_data_v2.parquet"

def safe_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, np.ndarray):
        return x.tolist()
    return list(x)

def shannon_entropy(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    c = Counter(tokens)
    n = len(tokens)
    ent = 0.0
    for k, v in c.items():
        p = v / n
        ent -= p * math.log(p + 1e-12)
    return ent

def longest_run_ratio(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    longest = 1
    curr = 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i-1]:
            curr += 1
            longest = max(longest, curr)
        else:
            curr = 1
    return longest / len(tokens)

def transitions(tokens: list[str]) -> tuple[int, int, float]:
    if len(tokens) < 2:
        return 0, 0, 0.0
    pairs = [(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)]
    c = Counter(pairs)
    n = len(pairs)
    n_unique = len(c)
    top_share = max(c.values()) / n if n else 0.0
    return n, n_unique, top_share

def zone_prefix(z: str) -> str:
    if not z:
        return ""
    return z.split("-", 1)[0]

def compute_seq_features(zone_seq_raw) -> dict:
    zseq = safe_list(zone_seq_raw)
    n = len(zseq)
    uniq = len(set(zseq)) if n else 0

    ent = shannon_entropy(zseq)
    run_ratio = longest_run_ratio(zseq)
    n_trans, n_utrans, top_tshare = transitions(zseq)

    pseq = [zone_prefix(z) for z in zseq]
    pent = shannon_entropy(pseq)
    prun = longest_run_ratio(pseq)
    pn_trans, pn_utrans, ptop = transitions(pseq)
    puniq = len(set(pseq)) if pseq else 0
    uniq_ratio = (uniq / n) if n else 0.0
    utrans_ratio = (n_utrans / n_trans) if n_trans else 0.0
    puniq_ratio = (puniq / n) if n else 0.0
    putrans_ratio = (pn_utrans / pn_trans) if pn_trans else 0.0

    return {
        "zone_entropy": ent,
        "zone_longest_run_ratio": run_ratio,
        "zone_unique_ratio": uniq_ratio,
        "zone_n_transitions": n_trans,
        "zone_unique_transition_ratio": utrans_ratio,
        "zone_top_transition_share": top_tshare,
        "prefix_entropy": pent,
        "prefix_longest_run_ratio": prun,
        "prefix_unique_ratio": puniq_ratio,
        "prefix_n_transitions": pn_trans,
        "prefix_unique_transition_ratio": putrans_ratio,
        "prefix_top_transition_share": ptop,
    }

def main():
    df = pd.read_parquet(IN_PATH)


    if "zone_sequence" not in df.columns:
        raise ValueError("not found")

    seq_feats = df["zone_sequence"].apply(compute_seq_features).apply(pd.Series)

    base = df.drop(columns=["zone_sequence"])
    out = pd.concat([base, seq_feats], axis=1)
    out.to_parquet(OUT_PATH, index=False)

    print("Shape:", out.shape)
    print(out["route_score"].value_counts())


if __name__ == "__main__":
    main()
