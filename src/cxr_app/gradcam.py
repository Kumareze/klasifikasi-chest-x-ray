"""Grad-CAM untuk model Keras 'flat' (Model(base.input, output))."""
import matplotlib
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model

from .config import IMG_SIZE


def build_gradcam_parts(model, last_conv_name):
    """Pisahkan model jadi: input -> fitur konvolusi terakhir, lalu head klasifikasi.

    Dipisah supaya tape bisa me-watch fitur konvolusi (base yang di-freeze
    tidak otomatis dilacak oleh GradientTape).
    """
    conv_layer = model.get_layer(last_conv_name)
    conv_model = Model(model.input, conv_layer.output)
    idx = model.layers.index(conv_layer)
    head_layers = model.layers[idx + 1:]
    return conv_model, head_layers


def make_gradcam_heatmap(parts, img_batch, class_index=None):
    """Hitung heatmap Grad-CAM (7x7, nilai 0-1) dan probabilitas semua kelas."""
    conv_model, head_layers = parts
    conv_out = conv_model(img_batch)
    with tf.GradientTape() as tape:
        tape.watch(conv_out)
        x = conv_out
        for layer in head_layers:
            x = layer(x)
        preds = x
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        class_score = preds[:, class_index]
    grads = tape.gradient(class_score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    heatmap = tf.nn.relu(heatmap)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), preds[0].numpy()


def overlay_heatmap(raw_uint8, heatmap, alpha=0.4):
    """Tumpuk heatmap (colormap jet) di atas citra asli; keluaran float 0-1."""
    hm = tf.image.resize(heatmap[..., None], (IMG_SIZE, IMG_SIZE)).numpy().squeeze()
    colored = matplotlib.colormaps["jet"](hm)[..., :3]
    base = raw_uint8.astype("float32") / 255.0
    return np.clip((1 - alpha) * base + alpha * colored, 0, 1)
