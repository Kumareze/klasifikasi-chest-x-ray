import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from tensorflow.keras import Model, layers  # noqa: E402

from src.cxr_app.gradcam import (build_gradcam_parts, make_gradcam_heatmap,  # noqa: E402
                                 overlay_heatmap)


def _tiny_model():
    inp = layers.Input((224, 224, 3))
    x = layers.Conv2D(8, 3, strides=32, padding="same", activation="relu", name="conv_last")(inp)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(4, activation="softmax")(x)
    return Model(inp, out)


def test_gradcam_bentuk_dan_normalisasi():
    model = _tiny_model()
    model.get_layer("conv_last").trainable = False  # meniru base yang di-freeze
    parts = build_gradcam_parts(model, "conv_last")
    batch = np.random.rand(1, 224, 224, 3).astype("float32")
    heatmap, probs = make_gradcam_heatmap(parts, batch)
    assert heatmap.shape == (7, 7)
    assert 0.0 <= heatmap.min() and heatmap.max() <= 1.0
    assert probs.shape == (4,) and abs(probs.sum() - 1.0) < 1e-4
    np.testing.assert_allclose(probs, model(batch).numpy()[0], atol=1e-5)


def test_overlay_rentang():
    raw = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    out = overlay_heatmap(raw, np.random.rand(7, 7).astype("float32"))
    assert out.shape == (224, 224, 3) and 0.0 <= out.min() and out.max() <= 1.0
