from __future__ import annotations
from pathlib import Path
from collections import Counter
import pandas as pd


INTERIM = Path("data/interim")
PROCESSED = Path("data/processed")

IN_FILE = INTERIM / "routes_base_2metros.parquet"
OUT_FILE = PROCESSED / "features_v1.parquet"


def zone_features(zone_seq) -> dict:
    if zone_seq is None or len(zone_seq) == 0:
        return {
            "unique_zones": 0,
            "zone_switches": 0,
            "zone_revisits": 0,
            "zone_persistence_ratio": None,
        }

    zone_seq = list(zone_seq)
    unique_zones = len(set(zone_seq))

    switches = sum(
        1 for i in range(1, len(zone_seq))
        if zone_seq[i] != zone_seq[i - 1]
    )

    counts = Counter(zone_seq)
    revisits = sum(v - 1 for v in counts.values() if v > 1)

    persistence_ratio = unique_zones / len(zone_seq)

    return {
        "unique_zones": unique_zones,
        "zone_switches": switches,
        "zone_revisits": revisits,
        "zone_persistence_ratio": persistence_ratio,
    }

def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(IN_FILE)

    feature_rows = []

    for _, r in df.iterrows():
        zf = zone_features(r["zone_sequence"])

        row = {
            "route_id": r["route_id"],
            "metro": r["metro"],
            "route_score": r["route_score"],
            # "stops": r["stops"],
            "n_stops": r["n_stops"],
            "n_packages": r["n_packages"],
            "packages_per_stop": r["n_packages"] / r["n_stops"] if r["n_stops"] > 0 else None,
            "time_window_ratio": r["packages_with_time_window"] / r["n_packages"] if r["n_packages"] > 0 else None,
            "avg_service_time": r["avg_service_time"],
            "total_service_time": r["total_service_time"],
        }

        row.update(zf)
        feature_rows.append(row)

    feat = pd.DataFrame(feature_rows)

    print(feat.head())
    print("\Summary:")
    print(feat.describe())

    feat.to_parquet(OUT_FILE, index=False)
    print("saved")


if __name__ == "__main__":
    main()
