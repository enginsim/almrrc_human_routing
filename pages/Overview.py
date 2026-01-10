import streamlit as st
import matplotlib.pyplot as plt
from app.utils import load_data, infer_columns

st.title("Overview")

df = load_data()
meta = infer_columns(df)
target = meta["target"]

if not target:
    st.warning("Error")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Total routes", f"{len(df):,}")
if "metro" in df.columns:
    c2.metric("Cities", f"{df['metro'].nunique():,}")
if "station_code" in df.columns:
    c3.metric("Stations", f"{df['station_code'].nunique():,}")

st.subheader("Route score distribution")
counts = df[target].value_counts(dropna=False)

fig = plt.figure()
plt.bar(counts.index.astype(str), counts.values)
plt.xlabel("Route score")
plt.ylabel("Count")
st.pyplot(fig, clear_figure=True)

if "metro" in df.columns:
    st.subheader("Route score by city")
    tab = (
        df.groupby(["metro", target])
          .size()
          .reset_index(name="count")
    )
    metros = tab["metro"].unique().tolist()
    scores = tab[target].unique().tolist()

    pivot = tab.pivot(index="metro", columns=target, values="count").fillna(0)
    fig2 = plt.figure()
    bottom = None
    for s in pivot.columns:
        vals = pivot[s].values
        if bottom is None:
            plt.bar(pivot.index.astype(str), vals, label=str(s))
            bottom = vals
        else:
            plt.bar(pivot.index.astype(str), vals, bottom=bottom, label=str(s))
            bottom = bottom + vals
    plt.xlabel("City")
    plt.ylabel("Count")
    plt.legend(title="Route score")
    st.pyplot(fig2, clear_figure=True)
