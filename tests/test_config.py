from src.cxr_app import config


def test_empat_kelas():
    assert len(config.CLASS_NAMES) == 4
    assert "Normal" in config.CLASS_NAMES


def test_model_terdaftar():
    assert set(config.MODELS) == {"MobileNetV2", "DenseNet121"}
    for cfg in config.MODELS.values():
        assert cfg["file"].endswith(".keras")
        assert cfg["last_conv"]
