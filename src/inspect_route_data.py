import numpy as np
import json
from pathlib import Path
from collections import Counter, defaultdict
from __future__ import annotations



RAW = Path("data/raw")
ROUTE_DATA = RAW / "route_data.json"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def median_coord(coords: list[tuple[float, float]]) -> tuple[float, float] | None:
    if not coords:
        return None
    arr = np.array(coords, dtype=float)
    return float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))


def main():
    route_data = load_json(ROUTE_DATA)
    print(f"route_data: {len(route_data):,} routes")
    sample_rid = next(iter(route_data.keys()))
    print(sorted(route_data[sample_rid].keys()))
    station_counts = Counter()
    station_coords = defaultdict(list)

    for rid, r in route_data.items():
        sc = r.get("station_code")
        if sc is None:
            continue
        station_counts[sc] += 1

        stops = r.get("stops", {}) or {}
        for _, s in stops.items():
            if str(s.get("type", "")).strip().lower() == "station":
                lat = s.get("lat")
                lng = s.get("lng")
                if lat is not None and lng is not None:
                    station_coords[sc].append((lat, lng))
                break

    print("\nTop stations by route count:")
    for sc, n in station_counts.most_common(20):
        print(f"  {sc}: {n:,}")

    reps = []
    for sc, n in station_counts.items():
        rep = median_coord(station_coords.get(sc, []))
        if rep is None:
            reps.append((sc, n, None, None))
        else:
            reps.append((sc, n, rep[0], rep[1]))

    reps.sort(key=lambda x: x[1], reverse=True)

    for sc, n, lat, lng in reps[:12]:
        if lat is None:
            print(f"  {sc}: routes={n:,}  lat/lng=missing")
        else:
            print(f"  {sc}: routes={n:,}  lat={lat:.5f}  lng={lng:.5f}")

    top2 = [sc for sc, _ in station_counts.most_common(2)]
    print(f"  Top 1: {top2[0]}")
    print(f"  Top 2: {top2[1]}")


if __name__ == "__main__":
    main()
