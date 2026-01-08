from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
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


def main():
    df = pd.read_parquet(DATA).copy()
    df["y_binary"] = (df["route_score"] == "High").astype(int)

    X = df[FEATURES]
    y = df["y_binary"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "RandomForest (balanced)": RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
            min_samples_leaf=2
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            random_state=42,
            max_depth=6,
            learning_rate=0.08,
            max_iter=300
        )
    }

    for name, model in models.items():
        print(f"\n*********************")
        print(f"Binary Model: {name}")

        aucs = []
        cms = []

        for fold, (tr, te) in enumerate(skf.split(X, y), 1):
            X_train, X_test = X.iloc[tr], X.iloc[te]
            y_train, y_test = y.iloc[tr], y.iloc[te]

            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            proba = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, proba)
            aucs.append(auc)

            print(f"\n--- Fold {fold} --- AUC={auc:.3f}")
            print(classification_report(y_test, pred, digits=3))

            cm = confusion_matrix(y_test, pred, labels=[1, 0])
            cms.append(cm)

        print(f"\nMean AUC across folds: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")

        mean_cm = np.mean(cms, axis=0)
        print("\nMean Confusion Matrix:")
        print(pd.DataFrame(mean_cm, index=["True High", "True NotHigh"], columns=["Pred High", "Pred NotHigh"]))


if __name__ == "__main__":
    main()
