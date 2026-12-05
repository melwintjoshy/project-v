# Brain MRI Classification API

FastAPI inference service for two binary MRI classifiers:

1. **EfficientNetB5 (TensorFlow/Keras)** — the original `keras_model.keras` model.
2. **DINOv3 ViT-B/16 (PyTorch/Hugging Face)** — the newly integrated `dinov3_asd_best.pth` checkpoint.

Both use the same output classes: `Control (0)` and `Treatment (1)`. Both accept 3D NIfTI MRI volumes (`.nii` or `.nii.gz`) and average the predictions from three central axial slices.

## Project structure

```text
brain_mri_inference/
├── app.py
├── requirements.txt
├── keras_model.keras             # add your original Keras weights here
├── dinov3_asd_best.pth           # included
└── dinov3_processor/
    └── preprocessor_config.json  # included
```

## Install

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

TensorFlow and PyTorch GPU support varies by operating system and hardware. CPU inference is supported. On Apple Silicon, PyTorch can use MPS when available; TensorFlow may require the platform-specific installation instructions for your macOS/Python combination.

## DINOv3 backbone access

The checkpoint contains the trained state dictionary and metadata, but the model code reconstructs the DINOv3 backbone with `AutoModel.from_pretrained(checkpoint["model_id"])`, exactly as in the supplied notebook. Therefore, the Hugging Face pretrained backbone must be downloadable/cached and your account must have access to the model repository.

If the repository is gated, accept its access terms on Hugging Face and set a token before starting the API:

```bash
export HF_TOKEN=hf_your_token
```

For a fine-grained token, enable access to public gated repositories. The account
behind the token must also have accepted the model repository's access terms.
Restart the API after changing the token. Do not commit your token to source
control. If the model files are already cached locally, configure the Hugging
Face cache as appropriate for your environment.

## Add the EfficientNet weights

Copy your original `keras_model.keras` into this directory, or set:

```bash
export MODEL_PATH=/absolute/path/to/keras_model.keras
```

DINOv3 paths can also be overridden:

```bash
export DINO_CHECKPOINT_PATH=/absolute/path/to/dinov3_asd_best.pth
export DINO_PROCESSOR_PATH=/absolute/path/to/dinov3_processor
```

## Start the API

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open the sample upload interface at http://localhost:8000. It lets you select
EfficientNetB5 or DINOv3, upload a `.nii` / `.nii.gz` scan, and view the
classification probabilities. Interactive Swagger docs are at
http://localhost:8000/docs.

## Run tests

Install the development dependencies and run the test suite:

```bash
pip install -r requirements-dev.txt
pytest
```

Tests use synthetic NIfTI volumes and mock model loading/inference, so they do not
download the DINOv3 backbone or require the model checkpoints to run.

## Endpoints

| Endpoint | Model |
|---|---|
| `GET /health` | Reports whether each model loaded and any loading error |
| `POST /predict` | EfficientNetB5 |
| `POST /predict/dinov3` | DINOv3 ViT-B/16 |

Upload a `.nii` or `.nii.gz` file as the multipart field named `file`. Both
prediction endpoints accept an optional multipart field `include_gradcam` (default
`false`). When enabled, the response includes PNG data URLs for overlays on the
three central slices. EfficientNet uses Grad-CAM on its final convolutional layer;
DINOv3 uses gradient-weighted patch-token maps. These maps are visual aids, not
validated explanations of model decisions.

### Example: DINOv3

```bash
curl -X POST "http://localhost:8000/predict/dinov3" \
  -F "file=@/path/to/scan.nii.gz"
```

### Example: EfficientNetB5

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@/path/to/scan.nii.gz"
```

### DINOv3 response shape

```json
{
  "model": "DINOv3 ViT-B/16",
  "patient_prediction": "Treatment",
  "patient_probability": 0.83,
  "control_probability": 0.17,
  "threshold": 0.5,
  "slice_results": [
    {
      "slice_index": 49,
      "probability": 0.81,
      "prediction": 1,
      "label": "Treatment"
    },
    {
      "slice_index": 50,
      "probability": 0.84,
      "prediction": 1,
      "label": "Treatment"
    },
    {
      "slice_index": 51,
      "probability": 0.84,
      "prediction": 1,
      "label": "Treatment"
    }
  ],
  "volume_shape": [224, 224, 100],
  "device": "mps",
  "filename": "scan.nii.gz"
}
```

The values above are illustrative, not a real prediction.

## Preprocessing compatibility

### EfficientNetB5

The original Keras pipeline is retained:
- Select middle-1, middle, middle+1 axial slices.
- Normalize each slice independently to `[0, 1]`.
- Convert grayscale to RGB.
- Resize to `456 × 456`.
- Apply `tf.keras.applications.efficientnet.preprocess_input` to the image scaled by 255.
- Predict the three slices and average the sigmoid probabilities.

### DINOv3 ViT-B/16

The implementation follows `ASDMelwin/finalfordecember4.ipynb` and its README:
- Select the three central axial slices using offsets `[-1, 0, 1]`, clamped to the volume boundaries.
- Replace NaN and infinite values.
- Min-max normalize each slice independently.
- Scale to 8-bit `[0, 255]`.
- Convert grayscale to RGB.
- Run the saved Hugging Face image processor (`224 × 224`, ImageNet mean/std).
- Run the custom `DINOv3Classifier` with the checkpoint's `model_id` and `num_unfrozen_blocks`.
- Apply sigmoid to each slice logit.
- Average the three probabilities; threshold at `0.5`.

The DINOv3 model architecture has been recreated from the notebook's `DINOv3Classifier` definition. The checkpoint is loaded with `weights_only=True`, then `model_state_dict` is applied.

## Model loading behavior

Each model is loaded independently during application startup. If one model is unavailable, the API can still start with the other model. Check `GET /health` for per-model loading status and error details. An unavailable model's prediction endpoint returns HTTP 503.

## Important

- The input must be a 3D NIfTI volume. The DINOv3 package documentation specifies skull-stripped MRI inputs compatible with its training preprocessing.
- Do not change preprocessing or the threshold without validating the impact on model performance.
- This is an experimental research prototype, not a clinically validated diagnostic system. Predictions must not be used as standalone medical diagnoses or to make treatment decisions.
