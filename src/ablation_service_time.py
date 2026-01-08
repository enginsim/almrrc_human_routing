from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier

IN_PATH = "data/processed/model_data_v2.parquet"
TARGET = "route_score"

SERVICE_TIME_COLS = ["avg_service_time", "total_service_time"]

def make_xy(df, drop_cols=None):
    y = df[TARGET].astype(str)
    X = df.drop(columns=[TARGET, "route_id"], errors="ignore")
    for col in ["station_code", "metro"]:
        if col in X.columns:
            X = X.drop(columns=[col])
    if drop_cols:
        X = X.drop(columns=[c for c in drop_cols if c in X.columns], errors="ignore")
    return X, y

def cv_score(X, y):
    model = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("clf", ExtraTreesClassifier(
            n_estimators=800,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=2
        ))
    ])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, f1s = [], []
    for tr, te in skf.split(X, y):
        model.fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        accs.append(accuracy_score(y.iloc[te], pred))
        f1s.append(f1_score(y.iloc[te], pred, average="macro"))
    return float(np.mean(accs)), float(np.mean(f1s))

def main():
    df = pd.read_parquet(IN_PATH)

    X_all, y = make_xy(df, drop_cols=None)
    X_nost, _ = make_xy(df, drop_cols=SERVICE_TIME_COLS)

    acc_all, f1_all = cv_score(X_all, y)
    acc_ns, f1_ns = cv_score(X_nost, y)
    print(f"With service-time    -> Acc={acc_all:.3f}, Macro-F1={f1_all:.3f}")
    print(f"Without service-time -> Acc={acc_ns:.3f}, Macro-F1={f1_ns:.3f}")

if __name__ == "__main__":
    main()
