"""Pemuatan model: hanya 1 model aktif di memori pada satu waktu."""
import gc

import streamlit as st

from .config import MODEL_DIR, MODELS
from .gradcam import build_gradcam_parts


@st.cache_resource(max_entries=1, show_spinner=False)
def load_model_bundle(name):
    """Muat model + bagian Grad-CAM. max_entries=1 membuang model sebelumnya."""
    import tensorflow as tf

    gc.collect()
    cfg = MODELS[name]
    path = MODEL_DIR / cfg["file"]
    if not path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {path}")
    model = tf.keras.models.load_model(path, compile=False)
    parts = build_gradcam_parts(model, cfg["last_conv"])
    return model, parts
