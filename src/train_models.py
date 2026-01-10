from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.base import clone
import joblib
from sklearn.metrics import precision_score, recall_score
USE_IMBLEARN = True
USE_XGBOOST = True

FIG_DIR = "reports/figures"
os.makedirs(FIG_DIR, exist_ok=True)

if USE_IMBLEARN:
    from imblearn.ensemble import BalancedRandomForestClassifier

if USE_XGBOOST:
    try:
        from xgboost import XGBClassifier
    except Exception as e:
        USE_XGBOOST = False


IN_PATH = "data/processed/model_data_v2.parquet"
MODEL_OUT = "models/best_model_v2.joblib"
TARGET = "route_score"

LABELS_STR = ["High", "Medium", "Low"]
LABELS_NUM = [0, 1, 2]


def make_xy(df: pd.DataFrame):
    y = df[TARGET].astype(str)
    X = df.drop(columns=[TARGET, "route_id"], errors="ignore")

    for col in ["station_code", "metro"]:
        if col in X.columns:
            X = X.drop(columns=[col])

    return X, y


def eval_model(
    name: str,
    pipe: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    labels,
    label_names=None,
    save_cm_png: bool = True,
):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, f1s = [], []
    cms = []

    oof_pred = pd.Series(index=y.index, dtype=object if y.dtype == "object" else y.dtype)

    for fold, (tr, te) in enumerate(skf.split(X, y), start=1):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]

        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)

        oof_pred.iloc[te] = pred

        acc = accuracy_score(yte, pred)
        f1m = f1_score(yte, pred, average="macro")

        accs.append(acc)
        f1s.append(f1m)

        cms.append(confusion_matrix(yte, pred, labels=labels))

        print(f"\n*** {name} | Fold {fold} ***")
        print(classification_report(yte, pred, zero_division=0))

    print(f"\n{name} | Accuracy: {np.mean(accs):.3f} ± {np.std(accs):.3f}")
    print(f"{name} | Macro-F1 : {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")

    cm_mean = np.mean(cms, axis=0)
    print(f"{name} | Mean Confusion Matrix")

    idx = label_names if label_names is not None else labels
    print(pd.DataFrame(cm_mean, index=idx, columns=idx))

    if save_cm_png:
        plot_labels = idx
        outpath = os.path.join(FIG_DIR, f"cm_oof_{name.replace(' ', '_').replace('(', '').replace(')', '')}.png")
        save_confusion_png(
            y_true=y,
            y_pred=oof_pred,
            labels=labels,
            title=f"{name} – OOF Confusion Matrix (5-fold CV)",
            outpath=outpath,
            normalize=None,
        )
        outpath_norm = os.path.join(FIG_DIR, f"cm_oof_{name.replace(' ', '_').replace('(', '').replace(')', '')}_norm_true.png")
        save_confusion_png(
            y_true=y,
            y_pred=oof_pred,
            labels=labels,
            title=f"{name} – OOF Confusion Matrix (normalised by true class)",
            outpath=outpath_norm,
            normalize="true",
        )
        print(f"Saved -> {outpath} and {outpath_norm}")

    return float(np.mean(accs)), float(np.mean(f1s))

def eval_binary_with_thresholds(name: str, pipe: Pipeline, X: pd.DataFrame, y_binary: pd.Series, thresholds=(0.5, 0.18)):
    oof_pred, oof_proba = oof_predictions_and_proba(pipe, X, y_binary, positive_label=1)
    for t in [0.5, 0.18]:
        yhat = (oof_proba >= t).astype(int)
        print("\nthr=", t)
        print("precision:", precision_score(y_binary, yhat))
        print("recall   :", recall_score(y_binary, yhat))
        print("f1       :", f1_score(y_binary, yhat))
    print("OOF proba summary:", oof_proba.describe())
    print("Share predicted High @0.18:", (oof_proba >= 0.18).mean())
    print("Share predicted High @0.50:", (oof_proba >= 0.50).mean())

    print("Mean proba for TRUE High:", oof_proba[y_binary==1].mean())
    print("Mean proba for TRUE Not-High:", oof_proba[y_binary==0].mean())

    for t in thresholds:
        y_hat = (oof_proba >= t).astype(int)
        outpath = os.path.join(FIG_DIR, f"cm_oof_{name.replace(' ', '_')}_thr_{str(t).replace('.', '_')}.png")
        outpath_norm = os.path.join(FIG_DIR, f"cm_oof_{name.replace(' ', '_')}_thr_{str(t).replace('.', '_')}_norm_true.png")

        save_confusion_png(
            y_true=y_binary,
            y_pred=y_hat,
            labels=[1, 0],
            display_labels=["High", "Not-High"],
            title=f"{name} – Binary OOF CM (thr={t})",
            outpath=outpath,
            normalize=None
        )
        save_confusion_png(
            y_true=y_binary,
            y_pred=y_hat,
            labels=[1, 0],
            display_labels=["High", "Not-High"],
            title=f"{name} – Binary OOF CM (thr={t}, normalised)",
            outpath=outpath_norm,
            normalize="true"
        )
        print(f"Saved binary confusion matrices (thr={t}) -> {outpath} and {outpath_norm}")


def save_confusion_png(y_true, y_pred, labels, title, outpath, normalize=None,display_labels=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    disp.plot(ax=ax, values_format=".2f" if normalize else "d", colorbar=False)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def oof_predictions_and_proba(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, positive_label=None):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_pred = pd.Series(index=y.index, dtype=object)
    oof_proba = pd.Series(index=y.index, dtype=float) if positive_label is not None else None

    for fold, (tr, te) in enumerate(skf.split(X, y), start=1):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]

        pipe_fold = clone(pipe)
        pipe_fold.fit(Xtr, ytr)

        pred = pipe_fold.predict(Xte)
        oof_pred.iloc[te] = pred

        if positive_label is not None:
            if not hasattr(pipe_fold, "predict_proba"):
                raise ValueError("error")
            proba = pipe_fold.predict_proba(Xte)
            classes = list(pipe_fold.classes_)
            if positive_label not in classes:
                raise ValueError(f"positive_label={positive_label} not in classes_={classes}")
            pos_col = classes.index(positive_label)
            oof_proba.iloc[te] = proba[:, pos_col]

    return oof_pred, oof_proba

def main():
    df = pd.read_parquet(IN_PATH)
    X, y = make_xy(df)
    le = LabelEncoder()
    y_xgb = pd.Series(le.fit_transform(y), index=y.index)
    class_names = list(le.classes_)
    print("XGBoost class order:", class_names)

    imputer = SimpleImputer(strategy="median")
    models: dict[str, Pipeline] = {}
    models["LogReg (baseline)"] = Pipeline(steps=[
        ("impute", imputer),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])

    models["ExtraTrees (balanced)"] = Pipeline(steps=[
        ("impute", imputer),
        ("clf", ExtraTreesClassifier(
            n_estimators=800,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=2,
        )),
    ])

    models["RandomForest (balanced)"] = Pipeline(steps=[
        ("impute", imputer),
        ("clf", RandomForestClassifier(
            n_estimators=800,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=2,
        )),
    ])

    if USE_IMBLEARN:
        models["BalancedRF (imblearn)"] = Pipeline(steps=[
            ("impute", imputer),
            ("clf", BalancedRandomForestClassifier(
                n_estimators=800,
                random_state=42,
                n_jobs=-1,
                max_features="sqrt",
                min_samples_leaf=2,
            )),
        ])

    if USE_XGBOOST:
        models["XGBoost (multiclass)"] = Pipeline(steps=[
            ("impute", imputer),
            ("clf", XGBClassifier(
                n_estimators=800,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=42,
                num_class=3,
            )),
        ])

    results = []
    best = None
    best_score = -1.0

    for name, pipe in models.items():
        print("\n" + "=" * 70)
        print("MODEL:", name)
        print("=" * 70)

        is_xgb = name.startswith("XGBoost")

        if is_xgb:
            y_used = y_xgb
            labels = LABELS_NUM
            label_names = class_names
        else:
            y_used = y
            labels = LABELS_STR
            label_names = LABELS_STR

        acc, f1m = eval_model(
            name=name,
            pipe=pipe,
            X=X,
            y=y_used,
            labels=labels,
            label_names=label_names,
        )

        results.append({"model": name, "acc_mean": acc, "macro_f1_mean": f1m})

        if f1m > best_score:
            best_score = f1m
            best = (name, pipe)

    res_df = pd.DataFrame(results).sort_values("macro_f1_mean", ascending=False)
    print("\n*** Summary (sorted by Macro-F1) ***")
    print(res_df)

    os.makedirs("models", exist_ok=True)
    best_name, best_pipe = best
    is_xgb_best = best_name.startswith("XGBoost")
    y_fit = y_xgb if is_xgb_best else y

    best_pipe.fit(X, y_fit)

    payload = {
        "best_name": best_name,
        "model": best_pipe,
        "label_encoder": le if is_xgb_best else None,
        "label_order": class_names if is_xgb_best else LABELS_STR,
    }
    joblib.dump(payload, MODEL_OUT)

    print("\nSaved best:", best_name, "->", MODEL_OUT)

    res_df.to_csv("models/model_cv_summary_v2.csv", index=False)

    y_binary = (y == "High").astype(int)

    rf_binary_pipe = Pipeline(steps=[
        ("impute", imputer),
        ("clf", RandomForestClassifier(
            n_estimators=800,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=2,
        )),
    ])

    _, oof_proba = oof_predictions_and_proba(
    pipe=rf_binary_pipe,
    X=X,
    y=y_binary,
    positive_label=1
    )

    ths = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y_binary, (oof_proba >= t).astype(int)) for t in ths]
    t_best = ths[int(np.argmax(f1s))]

    print("\nBest OOF threshold:", round(t_best, 3),
      "| Best OOF F1:", round(max(f1s), 3))


    eval_binary_with_thresholds(
        name="RandomForest_Binary_High_vs_NotHigh",
        pipe=rf_binary_pipe,
        X=X,
        y_binary=y_binary,
        thresholds=(0.5, 0.18)
    )



if __name__ == "__main__":
    main()
