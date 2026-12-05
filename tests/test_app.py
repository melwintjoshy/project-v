import nibabel as nib
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

import app as api


class FakeKerasModel:
    def predict(self, batch, verbose=0):
        assert batch.shape == (3, api.IMAGE_SIZE, api.IMAGE_SIZE, 3)
        return np.array([[0.2], [0.6], [0.7]], dtype=np.float32)


class FakeDinoModel:
    def __init__(self, logits):
        self.logits = iter(logits)

    def __call__(self, pixel_values):
        return torch.tensor([next(self.logits)], dtype=torch.float32)


@pytest.fixture
def nifti_file(tmp_path):
    path = tmp_path / "scan.nii.gz"
    volume = np.arange(8 * 8 * 5, dtype=np.float32).reshape(8, 8, 5)
    nib.save(nib.Nifti1Image(volume, np.eye(4)), path)
    return path


@pytest.fixture
def client(monkeypatch):
    def fake_load_dinov3():
        api.dino_model = FakeDinoModel([0.0, 1.0, 2.0])
        api.dino_processor = object()
        api.dino_device = torch.device("cpu")

    monkeypatch.setattr(api, "load_model", FakeKerasModel)
    monkeypatch.setattr(api, "load_dinov3", fake_load_dinov3)
    monkeypatch.setattr(api, "configure_tensorflow", lambda: None)
    with TestClient(api.app) as test_client:
        yield test_client


def test_preprocess_nifti_returns_three_normalized_rgb_slices(nifti_file):
    batch = api.preprocess_nifti(str(nifti_file))

    assert batch.shape == (3, api.IMAGE_SIZE, api.IMAGE_SIZE, 3)
    assert batch.dtype == np.float32
    assert np.isfinite(batch).all()
    # EfficientNet's preprocess_input is a pass-through; normalized input is [0, 255].
    assert batch.min() >= 0
    assert batch.max() <= 255


def test_preprocess_rejects_non_3d_nifti(tmp_path):
    path = tmp_path / "two-dimensional.nii"
    nib.save(nib.Nifti1Image(np.zeros((8, 8), dtype=np.float32), np.eye(4)), path)

    with pytest.raises(ValueError, match="Expected a 3D"):
        api.preprocess_nifti(str(path))


def test_efficientnet_inference_averages_slice_probabilities(monkeypatch):
    monkeypatch.setattr(api, "model", FakeKerasModel())
    monkeypatch.setattr(
        api, "preprocess_nifti", lambda _: np.zeros((3, api.IMAGE_SIZE, api.IMAGE_SIZE, 3))
    )

    result = api.infer("unused.nii")

    assert result["treatment_probability"] == pytest.approx(0.5)
    assert result["control_probability"] == pytest.approx(0.5)
    assert result["predicted_class"] == "Control"
    assert result["slice_probabilities"] == pytest.approx([0.2, 0.6, 0.7])


def test_efficientnet_inference_rejects_non_finite_predictions(monkeypatch):
    class BadModel:
        def predict(self, batch, verbose=0):
            return np.array([[np.nan]])

    monkeypatch.setattr(api, "model", BadModel())
    monkeypatch.setattr(api, "preprocess_nifti", lambda _: np.zeros((3, 1, 1, 3)))

    with pytest.raises(RuntimeError, match="non-finite"):
        api.infer("unused.nii")


def test_dinov3_checkpoint_loader_maps_transformers_layer_prefix():
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Module()
            self.backbone.layer = torch.nn.Linear(2, 2, bias=False)
            self.blocks = self.backbone.layer

    model = TinyModel()
    expected = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    checkpoint_state = {
        "backbone.model.layer.weight": expected.clone(),
        "blocks.weight": expected.clone(),
    }

    api._load_dinov3_state_dict(model, checkpoint_state)

    assert torch.equal(model.backbone.layer.weight, expected)


def test_efficientnet_gradcam_returns_three_dimensional_maps(monkeypatch):
    inputs = api.tf.keras.Input(shape=(8, 8, 1))
    features = api.tf.keras.layers.Conv2D(2, 3, activation="relu")(inputs)
    pooled = api.tf.keras.layers.GlobalAveragePooling2D()(features)
    outputs = api.tf.keras.layers.Dense(1, activation="sigmoid")(pooled)
    model = api.tf.keras.Model(inputs, outputs)
    monkeypatch.setattr(api, "model", model)

    predictions, heatmaps = api._efficientnet_gradcam(
        np.ones((3, 8, 8, 1), dtype=np.float32)
    )

    assert predictions.shape == (3,)
    assert heatmaps.shape == (3, 6, 6)
    assert np.isfinite(heatmaps).all()


def test_gradcam_overlay_is_a_png_data_url():
    image_data = api._make_gradcam_data_url(
        np.arange(64, dtype=np.float32).reshape(8, 8),
        np.ones((4, 4), dtype=np.float32),
    )

    assert image_data.startswith("data:image/png;base64,")


def test_dinov3_gradcam_returns_slice_overlays(monkeypatch, nifti_file):
    class TinyDinoWithFeatures:
        def __init__(self):
            self.backbone = torch.nn.Module()
            self.backbone.embeddings = torch.nn.Module()
            self.backbone.embeddings.register_tokens = torch.nn.Parameter(
                torch.zeros((1, 1, 4))
            )

        def forward_with_features(self, pixel_values):
            features = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)
            features.requires_grad_()
            logits = features[:, 2:, 0].mean(dim=1)
            return logits, features

    monkeypatch.setattr(api, "dino_model", TinyDinoWithFeatures())
    monkeypatch.setattr(api, "dino_device", torch.device("cpu"))
    monkeypatch.setattr(
        api, "preprocess_dinov3_slice", lambda _: torch.zeros((1, 3, 224, 224))
    )

    result = api.infer_dinov3(str(nifti_file), include_gradcam=True)

    assert len(result["gradcam_overlays"]) == 3
    assert [item["slice_index"] for item in result["gradcam_overlays"]] == [1, 2, 3]
    assert all(item["image_data"].startswith("data:image/png;base64,") for item in result["gradcam_overlays"])


def test_health_reports_both_models_loaded(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["models"]["efficientnet_b5"]["loaded"] is True
    assert response.json()["models"]["dinov3_vit_b16"]["loaded"] is True


def test_predict_rejects_wrong_file_extension(client):
    response = client.post("/predict", files={"file": ("scan.png", b"not nifti")})

    assert response.status_code == 415


def test_predict_returns_averaged_result(client, nifti_file):
    response = client.post(
        "/predict", files={"file": (nifti_file.name, nifti_file.read_bytes())}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "EfficientNetB5"
    assert body["filename"] == nifti_file.name
    assert body["treatment_probability"] == pytest.approx(0.5)


def test_predict_dinov3_reports_slice_and_patient_probabilities(
    client, monkeypatch, nifti_file
):
    def fake_preprocess(_):
        return torch.zeros((1, 3, 224, 224))

    monkeypatch.setattr(api, "preprocess_dinov3_slice", fake_preprocess)
    api.dino_model = FakeDinoModel([0.0, 1.0, 2.0])

    response = client.post(
        "/predict/dinov3", files={"file": (nifti_file.name, nifti_file.read_bytes())}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "DINOv3 ViT-B/16"
    assert body["volume_shape"] == [8, 8, 5]
    assert [item["slice_index"] for item in body["slice_results"]] == [1, 2, 3]
    expected_probability = np.mean(
        [
            0.5,
            torch.sigmoid(torch.tensor(1.0)).item(),
            torch.sigmoid(torch.tensor(2.0)).item(),
        ]
    )
    assert body["patient_probability"] == pytest.approx(expected_probability)

