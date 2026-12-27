import numpy as np
import pytest
from PIL import Image

pytest.importorskip("tensorflow")

from src.cxr_app.preprocessing import prepare_image  # noqa: E402


def test_bentuk_keluaran_dan_rentang():
    img = Image.fromarray(np.random.randint(0, 255, (299, 299), dtype=np.uint8))  # grayscale
    raw, batch = prepare_image(img, lambda x: x / 127.5 - 1.0)
    assert raw.shape == (224, 224, 3) and raw.dtype == np.uint8
    assert batch.shape == (1, 224, 224, 3)
    assert batch.min() >= -1.0 and batch.max() <= 1.0
