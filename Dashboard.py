import streamlit as st
from app.Home import * 

st.set_page_config(
    page_title="Human-Centric Route Analytics",
    layout="wide",
)

# Redirect immediately to Overview
st.switch_page("pages/Overview.py")
