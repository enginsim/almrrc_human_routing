import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


SAMPLE_PATH = Path("data/sample/model_data_v2_sample.csv")

st.markdown(
    "Click below to download a **sample file** that matches the model input schema. "
    "You can modify this file and upload it for scoring."
)

if SAMPLE_PATH.exists():
    with open(SAMPLE_PATH, "rb") as f:
        st.download_button(
            label="Download sample input data (CSV)",
            data=f,
            file_name="model_data_v2_sample.csv",
            mime="text/csv",
        )
else:
    st.warning("Sample file not found. Please check data/sample/ directory.")

st.title("Score New Data")

MODEL_PATH = Path("models/best_model_v2.joblib")

if not MODEL_PATH.exists():
    st.error(f"Model not found: {MODEL_PATH}")
    st.stop()

bundle = joblib.load(MODEL_PATH)

if isinstance(bundle, dict):
    model = bundle.get("model")
    label_encoder = bundle.get("label_encoder")
else:
    model = bundle
    label_encoder = None

if model is None or not hasattr(model, "predict"):
    st.error("Error with the loaded object")
    st.stop()

required = getattr(model, "feature_names_in_", None)
if required is not None:
    required = list(required)



uploaded = st.file_uploader("Upload CSV or Parquet", type=["csv", "parquet"])
if not uploaded:
    st.stop()

if uploaded.name.lower().endswith(".csv"):
    new_df = pd.read_csv(uploaded)
else:
    new_df = pd.read_parquet(uploaded)

st.subheader("Input preview")
st.dataframe(new_df.head(50), use_container_width=True)

if "route_score" in new_df.columns:
    st.info("Dropping 'route_score' from uploaded file (model expects features only).")
    new_df = new_df.drop(columns=["route_score"], errors="ignore")

X = new_df.copy()

if required is not None:
    missing = [c for c in required if c not in X.columns]
    extra = [c for c in X.columns if c not in required]

    if missing:
        st.error(
            "Uploaded data is missing required feature columns:\n\n"
            + ", ".join(missing[:30]) + (" ..." if len(missing) > 30 else "")
        )
        st.stop()

    if extra:
        st.warning(f"Dropping {len(extra)} extra columns not used by the model.")
        X = X.drop(columns=extra, errors="ignore")

    X = X[required]

pred = model.predict(X)

if label_encoder is not None:
    try:
        pred = label_encoder.inverse_transform(pred)
    except Exception:
        pass

out = new_df.copy()
out["predicted_route_score"] = np.array(pred).astype(str)

st.subheader("Scored output")
st.dataframe(out.head(200), use_container_width=True)

csv = out.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download predictions as CSV",
    data=csv,
    file_name="predictions.csv",
    mime="text/csv",
)
