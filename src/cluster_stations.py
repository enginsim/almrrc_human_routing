from __future__ import annotations
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


RAW = Path("data/raw")
ROUTE_DATA = RAW / "route_data.json"
OUT_METRO_MAP = Path("config/station_to_metro.csv")

def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    route_data = load_json(ROUTE_DATA)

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

    rows = []
    for sc, n_routes in station_counts.items():
        coords = station_coords.get(sc, [])
        if not coords:
            continue
        arr = np.array(coords, dtype=float)
        lat = float(np.median(arr[:, 0]))
        lng = float(np.median(arr[:, 1]))
        rows.append({"station_code": sc, "routes": n_routes, "lat": lat, "lng": lng})

    df = pd.DataFrame(rows).sort_values("routes", ascending=False).reset_index(drop=True)
    print(f"Stations with coords: {len(df)}")
    print(df.head(15).to_string(index=False))

    X = df[["lat", "lng"]].to_numpy()
    clustering = DBSCAN(eps=0.6, min_samples=1).fit(X)
    df["metro_id"] = clustering.labels_

    metro_summary = (
        df.groupby("metro_id")
          .agg(stations=("station_code", "count"),
               routes=("routes", "sum"),
               lat=("lat", "median"),
               lng=("lng", "median"))
          .sort_values("routes", ascending=False)
          .reset_index()
    )

    print(metro_summary.to_string(index=False))

    top2_metros = metro_summary["metro_id"].head(2).tolist()
    print(f"\nSelected: {top2_metros}")

    metro_name = {}
    for mid in metro_summary["metro_id"]:
        stations = df.loc[df["metro_id"] == mid, "station_code"].tolist()
        prefixes = [s[1:3] if len(s) >= 3 else s for s in stations]
        pref = Counter(prefixes).most_common(1)[0][0]
        name_map = {"LA": "Los Angeles", "SE": "Seattle", "CH": "Chicago", "BO": "Boston", "AU": "Austin"}
        metro_name[mid] = name_map.get(pref, f"Metro_{mid}")

    df["metro_name"] = df["metro_id"].map(metro_name)

    OUT_METRO_MAP.parent.mkdir(parents=True, exist_ok=True)
    df[["station_code", "metro_id", "metro_name", "routes", "lat", "lng"]].to_csv(OUT_METRO_MAP, index=False)

    for mid in top2_metros:
        sub = df[df["metro_id"] == mid].sort_values("routes", ascending=False)
        print(f"\City {mid} ({metro_name[mid]}): total_routes={sub['routes'].sum():,}, stations={len(sub)}")
        print(sub[["station_code", "routes"]].to_string(index=False))


if __name__ == "__main__":
    main()
