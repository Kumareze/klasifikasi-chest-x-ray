"""Konfigurasi bersama untuk aplikasi Streamlit."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "model"
EVAL_DIR = ROOT / "assets" / "evaluation"
SAMPLE_DIR = ROOT / "assets" / "samples"

IMG_SIZE = 224
ACCENT = "#0F62FE"

_DEFAULT_CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]


def load_class_names():
    """Urutan kelas harus sama dengan saat training (disimpan oleh notebook)."""
    path = MODEL_DIR / "class_names.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return _DEFAULT_CLASSES


CLASS_NAMES = load_class_names()

# Nama tampilan kelas
CLASS_DISPLAY = {
    "COVID": "COVID-19",
    "Lung_Opacity": "Lung Opacity",
    "Normal": "Normal",
    "Viral Pneumonia": "Viral Pneumonia",
}

# file model, jenis preprocessing, dan layer konvolusi terakhir untuk Grad-CAM
MODELS = {
    "MobileNetV2": {
        "file": "mobilenetv2.keras",
        "preprocess": "mobilenet_v2",
        "last_conv": "out_relu",
    },
    "DenseNet121": {
        "file": "densenet121.keras",
        "preprocess": "densenet",
        "last_conv": "relu",
    },
}

DISCLAIMER = (
    "Aplikasi ini hanya untuk keperluan edukasi dan tugas kuliah. "
    "Hasil prediksi dan heatmap Grad-CAM bukan alat diagnosis medis."
)
