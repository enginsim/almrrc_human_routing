import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from app.utils import load_data, add_derived_features, apply_filters

st.title("Feature Explorer")

df = add_derived_features(load_data())


filters = {}
with st.sidebar:
    st.header("Filters")
    metro = st.selectbox("City", ["All"] + sorted(df["metro"].dropna().astype(str).unique().tolist()))
    if metro != "All":
        filters["metro"] = metro

    station = st.selectbox("Station", ["All"] + sorted(df["station_code"].dropna().astype(str).unique().tolist()))
    if station != "All":
        filters["station_code"] = station

    scores = ["High", "Medium", "Low"]
    score_sel = st.multiselect("Route score", scores, default=scores)
    filters["route_score"] = score_sel

dff = apply_filters(df, filters)
st.caption(f"Filtered rows: {len(dff):,} / {len(df):,}")


FEATURES = [
    "n_stops",
    "n_sequence_stops",
    "n_packages",
    "packages_with_time_window",
    "timewindow_share",
    "avg_service_time",
    "total_service_time",
    "service_time_per_stop",
    "service_time_per_package",
    "zone_seq_len",
    "unique_zones",
    "zone_changes",
    "repeat_rate",
    "behaviour_complexity",
]

feat = st.selectbox("Feature", FEATURES, index=FEATURES.index("n_sequence_stops"))

st.subheader("Distribution by Route Score")

groups, labels = [], []
for s in ["High", "Medium", "Low"]:
    vals = dff.loc[dff["route_score"] == s, feat].dropna().values
    if len(vals) > 0:
        groups.append(vals)
        labels.append(s)

if not groups:
    st.info("No data for selected filters.")
else:
    fig = plt.figure()
    plt.boxplot(groups, labels=labels, showfliers=False)
    plt.xlabel("Route Score")
    plt.ylabel(feat.replace("_", " ").title())
    st.pyplot(fig, clear_figure=True)

st.subheader("Quick summary")
summary = (
    dff.groupby("route_score")[FEATURES]
       .mean(numeric_only=True)
       .round(3)
       .reindex(["High", "Medium", "Low"])
)
st.dataframe(summary, use_container_width=True)

st.subheader("Data preview")
st.dataframe(dff[[
    "route_id","station_code","metro","route_score",
    "n_stops","n_sequence_stops","n_packages","packages_with_time_window",
    "avg_service_time","total_service_time","zone_sequence",
    "zone_changes","unique_zones","behaviour_complexity"
]].head(200), use_container_width=True)
