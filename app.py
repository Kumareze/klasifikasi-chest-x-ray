"""Titik masuk aplikasi Streamlit: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Klasifikasi Chest X-Ray", page_icon="🫁", layout="wide",
                   initial_sidebar_state="collapsed")

from src.cxr_app import ui  # noqa: E402

ui.main()
