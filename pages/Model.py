import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

st.title("Model")

MODEL_PATH = Path("models/best_model_v2.joblib")
DATA_PATH = Path("data/processed/model_data_v2.parquet")
CV_PATH = Path("model_cv_summary_v2.csv")


if not MODEL_PATH.exists():
    st.error(f"File not found: {MODEL_PATH}")
    st.stop()
if not DATA_PATH.exists():
    st.error(f"Not found: {DATA_PATH}")
    st.stop()

bundle = joblib.load(MODEL_PATH)
if not isinstance(bundle, dict) or "model" not in bundle:
    st.error("Unexpected format")
    st.stop()

model = bundle["model"]
label_encoder = bundle.get("label_encoder")
label_order = bundle.get("label_order")
best_name = bundle.get("best_name")

df = pd.read_parquet(DATA_PATH)

st.caption(f"Loaded model: {MODEL_PATH.name}")
if best_name:
    st.write("Best model name:", best_name)
st.write("Bundle keys:", list(bundle.keys()))
st.caption(f"Loaded feature table: {DATA_PATH.name}  |  Rows: {len(df):,}  |  Cols: {df.shape[1]}")

TARGET = "route_score"
if TARGET not in df.columns:
    st.error("No 'route_score' column found in model_data_v2.parquet")
    st.stop()


FEATURE_GROUPS = {
    "Operational load": [
        "n_stops", "n_sequence_stops", "n_packages", "packages_with_time_window"
    ],
    "Service effort": [
        "avg_service_time", "total_service_time"
    ],
    "Zone-sequence behaviour": [
        "zone_entropy", "zone_longest_run_ratio", "zone_unique_ratio", "zone_n_transitions",
        "zone_unique_transition_ratio", "zone_top_transition_share"
    ],
    "Prefix-sequence behaviour": [
        "prefix_entropy", "prefix_longest_run_ratio", "prefix_unique_ratio", "prefix_n_transitions",
        "prefix_unique_transition_ratio", "prefix_top_transition_share"
    ],
}

with st.expander("Feature groups used in v2"):
    for k, cols in FEATURE_GROUPS.items():
        present = [c for c in cols if c in df.columns]
        st.write(f"**{k}** ({len(present)})")
        st.code(", ".join(present))


drop_cols = ["route_id", "station_code", "metro", TARGET]
X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
y_true = df[TARGET].astype(str).values


required = getattr(model, "feature_names_in_", None)
if required is not None:
    required = list(required)
    missing = [c for c in required if c not in X.columns]
    extra = [c for c in X.columns if c not in required]

    if missing:
        st.error("Missing columns required by the model:\n\n" + ", ".join(missing))
        st.stop()

    if extra:
        st.info(f"Dropping {len(extra)} extra columns not used by the model.")
    X = X[required]


y_pred = model.predict(X)


if label_encoder is not None:
    try:
        y_pred = label_encoder.inverse_transform(y_pred)
    except Exception:
        pass

y_pred = np.array(y_pred).astype(str)


st.subheader("Sanity-check metrics on model_data_v2")
acc = (y_pred == y_true).mean()
st.metric("Accuracy", f"{acc:.3f}")


labels = ["High", "Medium", "Low"]
present_labels = [l for l in labels if l in set(y_true) | set(y_pred)]


labels = ["High", "Medium", "Low"]
present_labels = [l for l in labels if l in set(y_true) | set(y_pred)]

cm = confusion_matrix(y_true, y_pred, labels=present_labels)

fig, ax = plt.subplots(figsize=(4, 3))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=present_labels)
disp.plot(ax=ax, values_format="d", colorbar=False)
ax.set_title("Confusion matrix")
st.pyplot(fig)
plt.close(fig)


with st.expander("Classification report"):
    st.text(classification_report(y_true, y_pred, labels=present_labels, zero_division=0))


if CV_PATH.exists():
    st.subheader("Cross-validation summary (v2)")
    cv = pd.read_csv(CV_PATH)
    st.dataframe(cv, use_container_width=True)


if hasattr(model, "predict_proba"):
    classes = getattr(model, "classes_", None)
    if classes is not None and "High" in [str(x) for x in classes]:
        high_idx = list(map(str, classes)).index("High")
        proba_high = model.predict_proba(X)[:, high_idx]

        st.subheader("High vs Not-High screening (threshold)")
        t = st.slider("Decision threshold for High", 0.05, 0.50, 0.18, 0.01)

        y_bin = np.where(proba_high >= t, "High", "Not-High")
        y_true_bin = np.where(y_true == "High", "High", "Not-High")

     
        cm2 = confusion_matrix(y_true_bin, y_bin, labels=["High", "Not-High"])

        fig2, ax2 = plt.subplots(figsize=(4, 3))
        disp2 = ConfusionMatrixDisplay(confusion_matrix=cm2, display_labels=["High", "Not-High"])
        disp2.plot(ax=ax2, values_format="d", colorbar=False)
        ax2.set_title(f"High vs Not-High (threshold={t:.2f})")
        st.pyplot(fig2)
        plt.close(fig2)


        u, c = np.unique(y_bin, return_counts=True)
        st.write("Predicted counts:", {str(k): int(v) for k, v in zip(u, c)})
