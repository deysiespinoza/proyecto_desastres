"""Prueba de integración del nuevo endpoint de visión y su contrato de preprocesamiento."""
from __future__ import annotations

import io
from PIL import Image

from sentinel.inference_vision import VisionAnalyzer, convertir_a_rgb_seguro
from sentinel.model_loader import ModelManager, _LoadedEntry
from tests.conftest import make_png_bytes


def test_vision_endpoint_integration_with_rgba_and_coords(test_context):
    client, _, _ = test_context
    rgba_png = make_png_bytes(120, 90, mode="RGBA")
    resp = client.post(
        "/api/v1/analyze/image",
        files={"file": ("junin_rgba.png", rgba_png, "image/png")},
        data={"lat": "-12.0651", "lon": "-75.2049", "event_time": "2026-12-15T10:30:00"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["modality"] == "image"
    assert body["task"] == "binary_flood_classification"
    assert body["status"] == "executed"
    assert body["prediction"]["label"] in ("normal", "flooded")
    assert set(body["prediction"]["probabilities"].keys()) == {"normal", "flooded"}
    assert body["location"] == {"lat": -12.0651, "lon": -75.2049}
    assert body["verification_status"] == "pendiente"
    assert body["model"]["name"] == "sentinel-vision-flood"


def test_vision_endpoint_rejects_corrupt_and_invalid_extension(test_context):
    client, _, _ = test_context
    bad_ext = client.post("/api/v1/analyze/image", files={"file": ("nota.txt", b"hola", "text/plain")})
    assert bad_ext.status_code == 415

    corrupt = client.post("/api/v1/analyze/image", files={"file": ("roto.jpg", b"not-an-image", "image/jpeg")})
    assert corrupt.status_code == 400


def test_convertir_a_rgb_seguro_preserves_white_bg_for_alpha():
    rgba = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    rgb = convertir_a_rgb_seguro(rgba)
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (255, 255, 255)


def test_vision_analyzer_exact_pipeline_with_dummy_torch_module(tmp_path):
    """Comprueba el pipeline real de resize/normalización/softmax/T-scaling con un módulo PyTorch mínimo."""
    import torch
    import torch.nn as nn
    from torchvision import transforms

    class DummyNet(nn.Module):
        def forward(self, x):
            assert tuple(x.shape) == (1, 3, 224, 224)
            return torch.tensor([[0.2, 2.2]], dtype=torch.float32)

    mgr = ModelManager()
    bundle = {
        "model": DummyNet().eval(),
        "device": torch.device("cpu"),
        "transform": transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        ),
        "classes": ["normal", "flooded"],
        "temperature": 0.9927,
        "arch": "efficientnet_b0",
        "model_name": "sentinel-vision-flood",
        "model_version": "0.1.0",
        "variant": "02_EfficientNetB0_FineTuned",
    }
    mgr.get_or_load("vision", lambda: _LoadedEntry(value=bundle, metadata={}))
    analyzer = VisionAnalyzer(mgr)
    res = analyzer.analyze_bytes(make_png_bytes(320, 240, mode="RGB"), filename="prueba.png")
    assert res.prediction["label"] == "flooded"
    assert res.prediction["probabilities"]["flooded"] > res.prediction["probabilities"]["normal"]
    assert res.prediction["calibrated"] is True
