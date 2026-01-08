from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier


PROCESSED = Path("data/processed")
FIG_DIR = Path("reports/figures")
TAB_DIR = Path("reports/tables")

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

DATA = PROCESSED / "model_data_v1.parquet"

FEATURES = [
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
TARGET = "route_score"


def main():
    df = pd.read_parquet(DATA)
    X = df[FEATURES]
    y = df[TARGET]

    rf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
        min_samples_leaf=2
    )

    rf.fit(X, y)

    imp = (
        pd.Series(rf.feature_importances_, index=FEATURES)
        .sort_values(ascending=False)
        .rename("importance")
        .to_frame()
    )

    out_csv = TAB_DIR / "random_forest_feature_importance.csv"
    imp.to_csv(out_csv)

    plt.figure(figsize=(8, 5))
    imp["importance"].sort_values().plot(kind="barh")
    plt.title("Random Forest Feature Importance (Multiclass Route Score)")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()

    out_png = FIG_DIR / "random_forest_feature_importance.png"
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"Saved importance plot: {out_png}")
    print(imp.head(10).to_string())


if __name__ == "__main__":
    main()
