import os
import base64
import io
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import nibabel as nib
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.image import resize

MODEL_PATH = Path(os.getenv("MODEL_PATH", "keras_model.keras"))
IMAGE_SIZE = 456
NUM_SLICES = 3
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(512 * 1024 * 1024)))

model = None


def configure_tensorflow() -> None:
    """Enable GPU memory growth when a compatible GPU is available."""
    try:
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        # TensorFlow may already have initialized its devices.
        pass


def load_model():
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Model file not found: {MODEL_PATH.resolve()}. "
            "Place keras_model.keras beside app.py or set MODEL_PATH."
        )
    # The model was saved with the standard Keras EfficientNetB5 layers.
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def preprocess_nifti(nifti_path: str) -> np.ndarray:
    """
    Match the training pipeline:
      - read the 3D NIfTI volume
      - select middle-1, middle, middle+1 axial slices
      - normalize each slice independently to [0, 1]
      - convert grayscale to RGB
      - resize to 456x456
      - apply EfficientNet preprocessing
    Returns an array with shape (3, 456, 456, 3).
    """
    try:
        image = nib.load(nifti_path)
        volume = image.get_fdata(dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Could not read the uploaded NIfTI image: {exc}") from exc

    if volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D NIfTI volume, but received {volume.ndim} dimensions."
        )
    if any(dimension < 1 for dimension in volume.shape):
        raise ValueError("The NIfTI volume has an empty dimension.")

    middle_slice = volume.shape[2] // 2
    requested_indices = [middle_slice - 1, middle_slice, middle_slice + 1]

    processed_slices = []
    for slice_index in requested_indices[:NUM_SLICES]:
        valid_index = max(0, min(slice_index, volume.shape[2] - 1))
        slice_image = np.nan_to_num(
            volume[:, :, valid_index].copy(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        value_range = float(np.max(slice_image) - np.min(slice_image))
        if value_range == 0:
            slice_image = np.zeros_like(slice_image, dtype=np.float32)
        else:
            slice_image = (
                (slice_image - np.min(slice_image)) / value_range
            ).astype(np.float32)

        tensor = tf.convert_to_tensor(slice_image, dtype=tf.float32)
        tensor = tf.image.grayscale_to_rgb(tensor[..., tf.newaxis])
        tensor = resize(tensor, [IMAGE_SIZE, IMAGE_SIZE])
        tensor = preprocess_input(tensor * 255.0)

        processed_slices.append(tensor.numpy())

    batch = np.stack(processed_slices, axis=0).astype(np.float32)
    return batch


def infer(nifti_path: str, include_gradcam: bool = False) -> dict:
    batch = preprocess_nifti(nifti_path)
    gradcam_maps = None
    if include_gradcam:
        predictions, gradcam_maps = _efficientnet_gradcam(batch)
    else:
        predictions = np.asarray(model.predict(batch, verbose=0)).reshape(-1)

    if predictions.size == 0:
        raise RuntimeError("The model returned an empty prediction.")
    if not np.all(np.isfinite(predictions)):
        raise RuntimeError("The model returned a non-finite prediction.")

    # The training code averages the predictions from the three slices.
    treatment_probability = float(np.mean(predictions))
    treatment_probability = min(1.0, max(0.0, treatment_probability))

    result = {
        "treatment_probability": treatment_probability,
        "control_probability": 1.0 - treatment_probability,
        "predicted_class": (
            "Treatment" if treatment_probability > 0.5 else "Control"
        ),
        "threshold": 0.5,
        "slice_probabilities": [float(value) for value in predictions],
    }
    if include_gradcam:
        volume = nib.load(nifti_path).get_fdata(dtype=np.float32)
        middle_slice = volume.shape[2] // 2
        slice_indices = [
            max(0, min(index, volume.shape[2] - 1))
            for index in (middle_slice - 1, middle_slice, middle_slice + 1)
        ]
        result["gradcam_overlays"] = [
            {
                "slice_index": int(slice_index),
                "image_data": _make_gradcam_data_url(
                    volume[:, :, slice_index], gradcam_maps[position]
                ),
            }
            for position, slice_index in enumerate(slice_indices)
        ]
    return result


def _make_gradcam_data_url(slice_image: np.ndarray, heatmap: np.ndarray) -> str:
    """Blend a normalized heatmap over a grayscale MRI slice as a PNG data URL."""
    source = np.nan_to_num(
        np.asarray(slice_image, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    low, high = float(source.min()), float(source.max())
    if high > low:
        source = (source - low) / (high - low)
    else:
        source = np.zeros_like(source)
    source = (source * 255).clip(0, 255).astype(np.uint8)

    heat = np.nan_to_num(np.asarray(heatmap, dtype=np.float32))
    heat = np.maximum(heat, 0)
    peak = float(heat.max())
    if peak > 0:
        heat /= peak
    original_height, original_width = source.shape[:2]
    scale = min(1.0, 320 / max(original_height, original_width))
    output_size = (
        max(1, int(original_width * scale)),
        max(1, int(original_height * scale)),
    )

    gray = Image.fromarray(source).resize(output_size, Image.Resampling.BILINEAR)
    heat_image = Image.fromarray((heat * 255).astype(np.uint8)).resize(
        output_size, Image.Resampling.BILINEAR
    )
    values = np.asarray(heat_image, dtype=np.float32) / 255.0
    red = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    blue = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    colors = np.stack([red, green, blue], axis=-1)
    colors = (colors * 255).astype(np.uint8)
    overlay = Image.blend(gray.convert("RGB"), Image.fromarray(colors), 0.42)

    buffer = io.BytesIO()
    overlay.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _efficientnet_gradcam(batch: np.ndarray):
    """Return model predictions and Grad-CAM maps for an EfficientNet batch."""
    if model is None:
        raise RuntimeError("EfficientNetB5 is unavailable.")
    layers = model._flatten_layers(include_self=False, recursive=True)
    conv_layers = [
        layer for layer in layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]
    if not conv_layers:
        raise RuntimeError("Could not find a convolutional layer for Grad-CAM.")

    target_layer = conv_layers[-1]
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
    )
    with tf.GradientTape() as tape:
        features, predictions = grad_model(batch, training=False)
        probabilities = tf.reshape(predictions, [tf.shape(predictions)[0], -1])[:, 0]
        scores = tf.where(probabilities > 0.5, probabilities, 1.0 - probabilities)
        score_sum = tf.reduce_sum(scores)
    gradients = tape.gradient(score_sum, features)
    if gradients is None:
        raise RuntimeError("Could not calculate gradients for EfficientNet Grad-CAM.")

    channel_weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmaps = tf.nn.relu(tf.reduce_sum(features * channel_weights, axis=-1))
    heatmaps /= tf.reduce_max(heatmaps, axis=(1, 2), keepdims=True) + 1e-8
    return np.asarray(predictions).reshape(-1), heatmaps.numpy()




# ---------------------------------------------------------------------------
# DINOv3 model integration
# ---------------------------------------------------------------------------
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

DINO_CHECKPOINT_PATH = Path(
    os.getenv("DINO_CHECKPOINT_PATH", "dinov3_asd_best.pth")
)
DINO_PROCESSOR_PATH = Path(
    os.getenv("DINO_PROCESSOR_PATH", "dinov3_processor")
)
dino_model = None
dino_processor = None
dino_device = None


def _huggingface_error_message(model_id: str, error: Exception) -> str:
    """Return actionable guidance for common gated model download failures."""
    messages = []
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        messages.append(str(current))
        current = current.__cause__ or current.__context__

    details = " | ".join(message for message in messages if message)
    token = os.getenv("HF_TOKEN")
    if token:
        details = details.replace(token, "[redacted]")
    if "public gated repositories" in details or "403 Client Error" in details:
        return (
            f"Access denied to Hugging Face model {model_id}. Accept the model's "
            "access terms and use an HF_TOKEN whose fine-grained permissions allow "
            "access to public gated repositories. Hugging Face detail: "
            f"{details}"
        )
    return f"Could not load Hugging Face model {model_id}: {details or type(error).__name__}"


def _load_dinov3_state_dict(model: nn.Module, checkpoint_state: dict) -> None:
    """Load weights across Transformers versions with different ViT prefixes."""
    model_keys = set(model.state_dict())
    compatible_state = {}
    for key, value in checkpoint_state.items():
        current_key = key
        if key.startswith("backbone.model.layer."):
            candidate = key.replace("backbone.model.layer.", "backbone.layer.", 1)
            if candidate in model_keys and key not in model_keys:
                current_key = candidate
        compatible_state[current_key] = value
    model.load_state_dict(compatible_state)


class DINOv3Classifier(nn.Module):
    """Architecture reproduced from the supplied training notebook."""

    def __init__(self, model_id: str, num_unfrozen_blocks: int = 6):
        super().__init__()
        try:
            self.backbone = AutoModel.from_pretrained(
                model_id,
                token=os.getenv("HF_TOKEN") or None,
            )
        except Exception as exc:
            raise RuntimeError(_huggingface_error_message(model_id, exc)) from exc
        hidden_size = self.backbone.config.hidden_size

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        self.blocks = self._get_blocks()
        self.num_unfrozen_blocks = min(
            num_unfrozen_blocks, len(self.blocks)
        )
        if self.num_unfrozen_blocks > 0:
            for block in self.blocks[-self.num_unfrozen_blocks:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def _get_blocks(self):
        if hasattr(self.backbone, "layer"):
            blocks = self.backbone.layer
            if isinstance(blocks, nn.ModuleList):
                return blocks
        if hasattr(self.backbone, "layers"):
            blocks = self.backbone.layers
            if isinstance(blocks, nn.ModuleList):
                return blocks
        if hasattr(self.backbone, "encoder"):
            encoder = self.backbone.encoder
            for attr in ("layer", "layers"):
                blocks = getattr(encoder, attr, None)
                if isinstance(blocks, nn.ModuleList):
                    return blocks

        candidates = [
            module for _, module in self.backbone.named_modules()
            if isinstance(module, nn.ModuleList) and len(module) > 0
        ]
        for module in candidates:
            if len(module) == 12:
                return module
        raise RuntimeError("Could not locate DINOv3 transformer blocks.")

    def forward(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values)
        cls_feature = outputs.last_hidden_state[:, 0]
        logits = self.classifier(cls_feature)
        return logits.squeeze(1)

    def forward_with_features(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        cls_feature = outputs.last_hidden_state[:, 0]
        logits = self.classifier(cls_feature).squeeze(1)
        # Use the input to the final transformer block so gradients can flow
        # through that block and assign importance to spatial patch tokens.
        return logits, outputs.hidden_states[-2]

    def train(self, mode=True):
        super().train(mode)
        if mode:
            frozen_count = len(self.blocks) - self.num_unfrozen_blocks
            for block in self.blocks[:frozen_count]:
                block.eval()
        return self


def load_dinov3():
    global dino_model, dino_processor, dino_device
    if not DINO_CHECKPOINT_PATH.is_file():
        raise RuntimeError(
            f"DINOv3 checkpoint not found: {DINO_CHECKPOINT_PATH.resolve()}"
        )
    if not DINO_PROCESSOR_PATH.is_dir():
        raise RuntimeError(
            f"DINOv3 processor directory not found: {DINO_PROCESSOR_PATH.resolve()}"
        )

    dino_device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    checkpoint = torch.load(
        DINO_CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    dino_model = DINOv3Classifier(
        model_id=checkpoint["model_id"],
        num_unfrozen_blocks=checkpoint["num_unfrozen_blocks"],
    )
    _load_dinov3_state_dict(dino_model, checkpoint["model_state_dict"])
    dino_model.to(dino_device)
    dino_model.eval()

    dino_processor = AutoImageProcessor.from_pretrained(
        str(DINO_PROCESSOR_PATH),
        local_files_only=True,
        use_fast=True,
    )


def preprocess_dinov3_slice(slice_img: np.ndarray):
    slice_img = np.nan_to_num(
        slice_img.copy(), nan=0.0, posinf=0.0, neginf=0.0
    )
    min_value = np.min(slice_img)
    max_value = np.max(slice_img)
    if max_value - min_value == 0:
        slice_img = np.zeros_like(slice_img, dtype=np.float32)
    else:
        slice_img = (slice_img - min_value) / (max_value - min_value)

    slice_img = (slice_img * 255).clip(0, 255).astype(np.uint8)
    rgb_image = np.stack([slice_img] * 3, axis=-1)
    processed = dino_processor(
        images=rgb_image,
        return_tensors="pt",
    )
    return processed["pixel_values"].to(dino_device)


def infer_dinov3(nifti_path: str, include_gradcam: bool = False) -> dict:
    nii = nib.load(nifti_path)
    volume = nii.get_fdata()
    if volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D MRI volume, received shape {volume.shape}."
        )
    depth = volume.shape[2]
    if depth < 1:
        raise ValueError("MRI volume has no axial slices.")

    middle = depth // 2
    slice_indices = [
        max(0, min(middle + offset, depth - 1))
        for offset in (-1, 0, 1)
    ]
    slice_results = []
    gradcam_overlays = []

    for slice_index in slice_indices:
        pixel_values = preprocess_dinov3_slice(
            volume[:, :, slice_index]
        )
        if include_gradcam:
            with torch.enable_grad():
                logits, features = dino_model.forward_with_features(pixel_values)
                probability_tensor = torch.sigmoid(logits)
                target_score = torch.where(
                    probability_tensor >= 0.5, logits, -logits
                ).sum()
                gradients = torch.autograd.grad(target_score, features)[0]

            embedding_layer = getattr(dino_model.backbone, "embeddings", None)
            register_tokens = getattr(embedding_layer, "register_tokens", None)
            register_count = int(register_tokens.shape[1]) if register_tokens is not None else 0
            patch_tokens = features[:, 1 + register_count:, :]
            patch_gradients = gradients[:, 1 + register_count:, :]
            grid_size = int(round(patch_tokens.shape[1] ** 0.5))
            if grid_size * grid_size != patch_tokens.shape[1]:
                raise RuntimeError("Could not reshape DINOv3 patch tokens into a square map.")
            weights = patch_gradients.mean(dim=1, keepdim=True)
            heatmap = torch.relu((patch_tokens * weights).sum(dim=-1))
            heatmap = heatmap.reshape(grid_size, grid_size)
            heatmap = heatmap / (heatmap.max() + 1e-8)
            gradcam_overlays.append({
                "slice_index": int(slice_index),
                "image_data": _make_gradcam_data_url(
                    volume[:, :, slice_index], heatmap.detach().cpu().numpy()
                ),
            })
            probability = float(probability_tensor.detach().item())
        else:
            with torch.inference_mode():
                logits = dino_model(pixel_values)
                probability = torch.sigmoid(logits).item()

        prediction = int(probability >= 0.5)
        slice_results.append({
            "slice_index": int(slice_index),
            "probability": float(probability),
            "prediction": prediction,
            "label": "Treatment" if prediction == 1 else "Control",
        })

    patient_probability = float(np.mean([
        item["probability"] for item in slice_results
    ]))
    patient_prediction = (
        "Treatment" if patient_probability >= 0.5 else "Control"
    )
    result = {
        "model": "DINOv3 ViT-B/16",
        "patient_prediction": patient_prediction,
        "patient_probability": patient_probability,
        "control_probability": 1.0 - patient_probability,
        "threshold": 0.5,
        "slice_results": slice_results,
        "volume_shape": list(volume.shape),
        "device": str(dino_device),
    }
    if include_gradcam:
        result["gradcam_overlays"] = gradcam_overlays
    return result




@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, dino_model, dino_processor, dino_device
    configure_tensorflow()

    # Load each model independently: one unavailable model must not disable the other.
    try:
        model = load_model()
        app.state.efficientnet_error = None
    except Exception as exc:
        model = None
        app.state.efficientnet_error = f"{type(exc).__name__}: {exc}"

    try:
        load_dinov3()
        app.state.dinov3_error = None
    except Exception as exc:
        dino_model = None
        dino_processor = None
        app.state.dinov3_error = f"{type(exc).__name__}: {exc}"

    yield
    model = None
    dino_model = None
    dino_processor = None


app = FastAPI(
    title="Brain MRI Classification API",
    description=(
        "Inference API for EfficientNetB5 and DINOv3 ViT-B/16 brain MRI classifiers. "
        "Accepts 3D NIfTI files (.nii or .nii.gz)."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def frontend():
    """Serve the sample browser interface."""
    return FileResponse(Path(__file__).parent / "frontend" / "index.html")


@app.get("/health")
def health():
    efficientnet_loaded = model is not None
    dinov3_loaded = dino_model is not None
    return {
        "status": "ok" if (efficientnet_loaded or dinov3_loaded) else "no_models_loaded",
        "models": {
            "efficientnet_b5": {
                "loaded": efficientnet_loaded,
                "model_path": str(MODEL_PATH),
                "error": getattr(app.state, "efficientnet_error", None),
            },
            "dinov3_vit_b16": {
                "loaded": dinov3_loaded,
                "checkpoint_path": str(DINO_CHECKPOINT_PATH),
                "processor_path": str(DINO_PROCESSOR_PATH),
                "device": str(dino_device) if dino_device else None,
                "error": getattr(app.state, "dinov3_error", None),
            },
        },
    }


async def _save_nifti_upload(file: UploadFile):
    filename = (file.filename or "").lower()
    if not (filename.endswith(".nii") or filename.endswith(".nii.gz")):
        raise HTTPException(
            status_code=415,
            detail="Upload a NIfTI file with a .nii or .nii.gz extension.",
        )
    suffix = ".nii.gz" if filename.endswith(".nii.gz") else ".nii"
    temp_path = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_path = temp_file.name
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the {MAX_UPLOAD_BYTES}-byte upload limit.",
                    )
                temp_file.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        return temp_path
    except Exception:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        raise


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    include_gradcam: bool = Form(False),
):
    """Run the original EfficientNetB5 classifier."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="EfficientNetB5 is unavailable. Check /health and MODEL_PATH.",
        )
    temp_path = None
    try:
        temp_path = await _save_nifti_upload(file)
        result = await run_in_threadpool(infer, temp_path, include_gradcam)
        result["model"] = "EfficientNetB5"
        result["filename"] = Path(file.filename).name
        return result
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"EfficientNetB5 inference failed: {type(exc).__name__}: {exc}",
        ) from exc
    finally:
        await file.close()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/predict/dinov3")
async def predict_dinov3(
    file: UploadFile = File(...),
    include_gradcam: bool = Form(False),
):
    """Run the DINOv3 ViT-B/16 classifier."""
    if dino_model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "DINOv3 is unavailable. Check /health, checkpoint/processor paths, "
                "Hugging Face access and HF_TOKEN."
            ),
        )
    temp_path = None
    try:
        temp_path = await _save_nifti_upload(file)
        result = await run_in_threadpool(
            infer_dinov3, temp_path, include_gradcam
        )
        result["filename"] = Path(file.filename).name
        return result
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"DINOv3 inference failed: {type(exc).__name__}: {exc}",
        ) from exc
    finally:
        await file.close()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
