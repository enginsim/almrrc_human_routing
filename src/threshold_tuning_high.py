from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier

IN_PATH = "data/processed/model_data_v2.parquet"
TARGET = "route_score"
POS_LABEL = "High"

def make_xy(df):
    y = (df[TARGET].astype(str) == POS_LABEL).astype(int)
    X = df.drop(columns=[TARGET, "route_id"], errors="ignore")
    for col in ["station_code", "metro"]:
        if col in X.columns:
            X = X.drop(columns=[col])
    return X, y

def main():
    df = pd.read_parquet(IN_PATH)
    X, y = make_xy(df)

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

    best_thresholds = []
    aucs = []
    f1s_default = []
    f1s_tuned = []

    for fold, (tr, te) in enumerate(skf.split(X, y), start=1):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]

        model.fit(Xtr, ytr)
        proba = model.predict_proba(Xte)[:, 1]

        auc = roc_auc_score(yte, proba)
        aucs.append(auc)

        pred_default = (proba >= 0.5).astype(int)
        f1_def = f1_score(yte, pred_default)
        f1s_default.append(f1_def)

        thresholds = np.linspace(0.05, 0.95, 91)
        f1_by_t = [f1_score(yte, (proba >= t).astype(int)) for t in thresholds]
        t_best = thresholds[int(np.argmax(f1_by_t))]
        best_thresholds.append(float(t_best))

        pred_tuned = (proba >= t_best).astype(int)
        f1_t = f1_score(yte, pred_tuned)
        f1s_tuned.append(f1_t)

        print(f"\n=== Fold {fold} === AUC={auc:.3f} | F1@0.5={f1_def:.3f} | F1@t*={f1_t:.3f} | t*={t_best:.2f}")
        print(confusion_matrix(yte, pred_tuned))

    print("\n********")
    print(f"AUC mean: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    print(f"F1 default mean: {np.mean(f1s_default):.3f}")
    print(f"F1 tuned   mean: {np.mean(f1s_tuned):.3f}")
    print(f"Best threshold (mean): {np.mean(best_thresholds):.2f}")

if __name__ == "__main__":
    main()
