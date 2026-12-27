"""Preprocessing citra untuk inferensi (harus identik dengan saat training)."""
import numpy as np

from .config import IMG_SIZE


def get_preprocess_fn(kind):
    """Kembalikan fungsi preprocess_input sesuai arsitektur (import lazy)."""
    if kind == "mobilenet_v2":
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    elif kind == "densenet":
        from tensorflow.keras.applications.densenet import preprocess_input
    else:
        raise ValueError(f"Jenis preprocessing tidak dikenal: {kind}")
    return preprocess_input


def prepare_image(pil_img, preprocess_fn):
    """Ubah gambar PIL menjadi (raw_uint8 224x224x3, batch_float 1x224x224x3).

    Resize memakai tf.image.resize (bilinear), sama seperti pipeline tf.data
    saat training, supaya tidak ada selisih distribusi piksel.
    """
    import tensorflow as tf

    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    resized = tf.image.resize(arr, (IMG_SIZE, IMG_SIZE)).numpy()
    raw = np.clip(resized, 0, 255).astype(np.uint8)
    batch = preprocess_fn(resized[None, ...].copy())
    return raw, batch
