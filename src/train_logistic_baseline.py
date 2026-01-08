from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix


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

df = pd.read_parquet(DATA)

X = df[FEATURES]
y = df[TARGET]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

all_reports = []
cms = []

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    n_jobs=-1,
)),
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    print(f"\nFold {fold}")
    print(classification_report(y_test, y_pred, digits=3))

    cm = confusion_matrix(y_test, y_pred, labels=["High", "Medium", "Low"])
    cms.append(cm)

mean_cm = np.mean(cms, axis=0)
print("\nMean Confusion Matrix:")
print(pd.DataFrame(
    mean_cm,
    index=["High", "Medium", "Low"],
    columns=["High", "Medium", "Low"],
))
