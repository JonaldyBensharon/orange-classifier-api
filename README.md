# Orange Condition Classification API — LiteRT

FastAPI backend for the MobileNetV2 orange classifier. This package uses the exported `.tflite` model with Google's LiteRT Python runtime instead of loading the larger TensorFlow/Keras framework.

## Model contract

- Model: `model/mobilenetv2_orange_classifier.tflite`
- Classes, in output order: `blackspotted_orange`, `cankered_orange`, `fresh_orange`, `green_orange`, `rotten_orange`
- Input: RGB, `float32`, `[1, 224, 224, 3]`
- Resize: 224 × 224, bilinear with half-pixel centers (matching the default geometry of `tf.image.resize`)
- Preprocessing: `pixel / 127.5 - 1.0` (range `[-1, 1]`)
- Output: `float32`, `[1, 5]`, softmax probabilities

`class_names.json` and `model_config.json` are checked when the inference module loads. The interpreter is initialized once per process and uses one CPU thread.

## Run locally (Windows PowerShell)

Use Python 3.13 (64-bit) for consistency with the Docker image.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8080
```

Check health:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
```

Open `http://127.0.0.1:8080/docs` and send a JPEG, PNG, or WEBP image to `POST /predict` using the multipart field `file`.

Expected success response shape:

```json
{
  "kategori": "fresh_orange",
  "confidence": 0.99,
  "modelVersion": "v1"
}
```

The example values above are illustrative, not a promised prediction.

## Docker

```powershell
docker build -t orange-classifier-api:litert .
docker run --rm -p 8080:8080 -e PORT=8080 orange-classifier-api:litert
```

Then check `http://localhost:8080/health` and test `/predict`.

## Render deployment settings

Create a **Web Service** connected to the repository containing this folder. Choose **Docker** as the runtime and select the **Free** instance for the initial test. If this folder is the repository root, leave Root Directory blank. Render supplies the `PORT` environment variable; the Docker command listens on it.

No API key/authentication has been added in this package; treat the initial public endpoint as a test endpoint and do not send sensitive images. Free instances can spin down when idle and are not intended for production.

## Validation status

The model export was validated in the training notebook against the Keras model. The LiteRT backend was also tested locally with Python 3.13: the interpreter loaded successfully with input shape `[1, 224, 224, 3]` and output shape `[1, 5]`; `POST /predict` returned HTTP 200 for `jeruk_2.jpg`, with `rotten_orange` and confidence `0.9746446013450623`, matching the previously tested Keras backend on that image.

A Docker image build and a deployment-environment test have not yet been recorded. Complete those checks during deployment preparation. The resize implementation uses half-pixel bilinear interpolation to follow the default geometry of `tf.image.resize` without depending on TensorFlow.
