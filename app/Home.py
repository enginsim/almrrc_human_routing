import streamlit as st
from app.utils import load_data, infer_columns

st.set_page_config(page_title="Human-Centric Route Analytics", layout="wide")

st.title("Human-Centric Route Analytics")

try:
    df = load_data()
    meta = infer_columns(df)
except Exception as e:
    st.error(str(e))
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows", f"{len(df):,}")
col2.metric("Columns", f"{df.shape[1]:,}")

if meta["target"]:
    col3.metric("Target", meta["target"])
else:
    col3.metric("Target", "Not found")

if meta["groups"]:
    col4.metric("Group cols", ", ".join(meta["groups"]))
else:
    col4.metric("Group cols", "None detected")

st.subheader("Preview")
st.dataframe(df.head(50), use_container_width=True)
