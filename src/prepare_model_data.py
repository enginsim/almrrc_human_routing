from pathlib import Path
import pandas as pd

PROCESSED = Path("data/processed")
OUT = PROCESSED / "model_data_v1.parquet"

df = pd.read_parquet(PROCESSED / "features_v1.parquet")

FEATURE_COLS = [
    "n_stops",
    "n_packages",
    "packages_per_stop",
    "avg_service_time",
    "total_service_time",
    "unique_zones",
    "zone_switches",
    "zone_revisits",
    "zone_persistence_ratio",
]

model_df = df[["route_score", "metro"] + FEATURE_COLS].dropna().reset_index(drop=True)

print("Model Dataset Shape:", model_df.shape)
print(model_df["route_score"].value_counts())

model_df.to_parquet(OUT, index=False)
print(f"Saved to {OUT}")
