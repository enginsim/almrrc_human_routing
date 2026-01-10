import streamlit as st
import matplotlib.pyplot as plt
from app.utils import load_data, add_derived_features, apply_filters

st.title("Sequencing Behaviour")

df = add_derived_features(load_data())

filters = {}
with st.sidebar:
    st.header("Filters")
    metro = st.selectbox("Metro", ["All"] + sorted(df["metro"].dropna().astype(str).unique().tolist()))
    if metro != "All":
        filters["metro"] = metro

    scores = ["High", "Medium", "Low"]
    score_sel = st.multiselect("Route score", scores, default=scores)
    filters["route_score"] = score_sel

dff = apply_filters(df, filters)

st.subheader("Sequencing complexity vs operational load")
x = st.selectbox("X axis", ["n_stops", "n_packages", "packages_with_time_window", "timewindow_share"], index=0)
y = st.selectbox("Y axis", ["n_sequence_stops", "zone_changes", "unique_zones", "behaviour_complexity"], index=3)

fig = plt.figure()
for s in ["High", "Medium", "Low"]:
    sub = dff[dff["route_score"] == s]
    plt.scatter(sub[x], sub[y], label=s, alpha=0.6)
plt.xlabel(x.replace("_", " ").title())
plt.ylabel(y.replace("_", " ").title())
plt.legend(title="Route Score")
st.pyplot(fig, clear_figure=True)

st.subheader("Does better route quality associate with lower behavioural complexity?")
metric = st.selectbox("Complexity metric", ["n_sequence_stops", "zone_changes", "behaviour_complexity"], index=2)

means = dff.groupby("route_score")[metric].mean().reindex(["High","Medium","Low"])
fig2 = plt.figure()
plt.bar(means.index.astype(str), means.values)
plt.xlabel("Route Score")
plt.ylabel(f"Mean {metric.replace('_',' ').title()}")
st.pyplot(fig2, clear_figure=True)

