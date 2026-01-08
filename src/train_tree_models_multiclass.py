from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier


PROCESSED = Path("data/processed")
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


def eval_model(name, model, X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cms = []

    print(f"\n*********************")
    print(f"MODEL: {name}")

    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[tr], X.iloc[te]
        y_train, y_test = y.iloc[tr], y.iloc[te]

        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        print(f"\n--- Fold {fold} ---")
        print(classification_report(y_test, pred, digits=3))

        cm = confusion_matrix(y_test, pred, labels=["High", "Medium", "Low"])
        cms.append(cm)

    mean_cm = np.mean(cms, axis=0)
    print("\nMean Confusion Matrix:")
    print(pd.DataFrame(mean_cm))

    model.fit(X, y)
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
        print("\nTop feature importances:")
        print(imp.head(10).to_string())


def main():
    df = pd.read_parquet(DATA)
    X = df[FEATURES]
    y = df[TARGET]

    rf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
        max_depth=None,
        min_samples_leaf=2
    )

    hgb = HistGradientBoostingClassifier(
        random_state=42,
        max_depth=6,
        learning_rate=0.08,
        max_iter=300
    )

    eval_model("RandomForest(balanced)", rf, X, y)
    eval_model("HistGradientBoosting", hgb, X, y)


if __name__ == "__main__":
    main()
