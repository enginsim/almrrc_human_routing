from __future__ import annotations
import json
from pathlib import Path
from collections import Counter
import pandas as pd


RAW = Path("data/raw")
CONFIG = Path("config")
INTERIM = Path("data/interim")

ROUTE_DATA = RAW / "route_data.json"
PACKAGE_DATA = RAW / "package_data.json"
SEQUENCES = RAW / "actual_sequences.json"
STATION_METRO = CONFIG / "station_to_metro.csv"

OUT = INTERIM / "routes_base_2metros.parquet"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    INTERIM.mkdir(parents=True, exist_ok=True)

    route_data = load_json(ROUTE_DATA)
    package_data = load_json(PACKAGE_DATA)
    sequences = load_json(SEQUENCES)

    station_map = pd.read_csv(STATION_METRO)
    station_to_metro = dict(
        zip(station_map["station_code"], station_map["metro_name"])
    )

    rows = []

    for route_id, r in route_data.items():
        station_code = r.get("station_code")
        metro = station_to_metro.get(station_code)

        if metro not in {"Los Angeles", "Seattle"}:
            continue

        route_score = r.get("route_score")

        stops = r.get("stops", {}) or {}
        stop_ids = list(stops.keys())
        n_stops = len(stop_ids)
        seq = sequences.get(route_id, {}).get("actual", {})
        n_seq_stops = len(seq)

        pkgs_by_stop = package_data.get(route_id, {})
        n_packages = sum(len(pkgs) for pkgs in pkgs_by_stop.values())

        service_times = []
        time_window_count = 0

        for stop_pkgs in pkgs_by_stop.values():
            for p in stop_pkgs.values():
                st = p.get("planned_service_time_seconds")
                if st is not None:
                    service_times.append(st)

                tw = p.get("time_window", {})
                if tw.get("start_time_utc") and tw.get("end_time_utc"):
                    time_window_count += 1

        row = {
            "route_id": route_id,
            "station_code": station_code,
            "metro": metro,
            "route_score": route_score,
            "n_stops": n_stops,
            "n_sequence_stops": n_seq_stops,
            "n_packages": n_packages,
            "packages_with_time_window": time_window_count,
            "avg_service_time": (sum(service_times) / len(service_times)) if service_times else None,
            "total_service_time": sum(service_times) if service_times else None,
            "zone_sequence": [s.get("zone_id") for s in stops.values()],
        }

        rows.append(row)

    df = pd.DataFrame(rows)
    print(df["metro"].value_counts())
    print(df["route_score"].value_counts())

    df.to_parquet(OUT, index=False)


if __name__ == "__main__":
    main()
