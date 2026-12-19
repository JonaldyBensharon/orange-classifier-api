import json
from io import BytesIO
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mobilenetv2_orange_classifier.tflite"
CLASS_PATH = BASE_DIR / "class_names.json"
CONFIG_PATH = BASE_DIR / "model_config.json"

with CLASS_PATH.open("r", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)

with CONFIG_PATH.open("r", encoding="utf-8") as f:
    MODEL_CONFIG = json.load(f)

if len(CLASS_NAMES) != 5:
    raise ValueError("class_names.json harus berisi tepat lima kelas.")
if CLASS_NAMES != MODEL_CONFIG.get("class_names"):
    raise ValueError("Urutan class_names.json tidak cocok dengan model_config.json.")

# Use one interpreter with one CPU thread per API process. It is initialized
# once at import/startup rather than re-created for every prediction.
interpreter = Interpreter(model_path=str(MODEL_PATH), num_threads=1)
interpreter.allocate_tensors()

INPUT_DETAILS = interpreter.get_input_details()
OUTPUT_DETAILS = interpreter.get_output_details()
if len(INPUT_DETAILS) != 1 or len(OUTPUT_DETAILS) != 1:
    raise ValueError("Model harus memiliki tepat satu input dan satu output tensor.")

INPUT_INDEX = INPUT_DETAILS[0]["index"]
OUTPUT_INDEX = OUTPUT_DETAILS[0]["index"]
INPUT_SHAPE = tuple(int(x) for x in INPUT_DETAILS[0]["shape"])
OUTPUT_SHAPE = tuple(int(x) for x in OUTPUT_DETAILS[0]["shape"])
INPUT_DTYPE = INPUT_DETAILS[0]["dtype"]
OUTPUT_DTYPE = OUTPUT_DETAILS[0]["dtype"]

if INPUT_SHAPE != (1, 224, 224, 3):
    raise ValueError(f"Bentuk input TFLite tidak sesuai: {INPUT_SHAPE}")
if OUTPUT_SHAPE != (1, 5):
    raise ValueError(f"Bentuk output TFLite tidak sesuai: {OUTPUT_SHAPE}")
if INPUT_DTYPE != np.float32 or OUTPUT_DTYPE != np.float32:
    raise ValueError(
        f"Tipe tensor tidak sesuai: input={INPUT_DTYPE}, output={OUTPUT_DTYPE}"
    )


def resize_bilinear(image_array: np.ndarray, output_height: int, output_width: int) -> np.ndarray:
    """Bilinear resize using half-pixel centers, matching tf.image.resize defaults."""
    input_height, input_width, _ = image_array.shape

    y_scale = np.float32(input_height / output_height)
    x_scale = np.float32(input_width / output_width)
    y = (np.arange(output_height, dtype=np.float32) + np.float32(0.5)) * y_scale - np.float32(0.5)
    x = (np.arange(output_width, dtype=np.float32) + np.float32(0.5)) * x_scale - np.float32(0.5)
    y = np.maximum(y, 0.0)
    x = np.maximum(x, 0.0)

    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, input_height - 1)
    x1 = np.minimum(x0 + 1, input_width - 1)
    y_weight = (y - y0.astype(np.float32)).reshape(output_height, 1, 1)
    x_weight = (x - x0.astype(np.float32)).reshape(1, output_width, 1)

    top_left = image_array[y0[:, None], x0[None, :], :]
    top_right = image_array[y0[:, None], x1[None, :], :]
    bottom_left = image_array[y1[:, None], x0[None, :], :]
    bottom_right = image_array[y1[:, None], x1[None, :], :]

    top = top_left + (top_right - top_left) * x_weight
    bottom = bottom_left + (bottom_right - bottom_left) * x_weight
    return top + (bottom - top) * y_weight


def predict_pil_image(image: Image.Image) -> dict:
    # Match the documented RGB / 224x224 / bilinear / [-1, 1] preprocessing
    # without importing the full TensorFlow framework.
    image = image.convert("RGB")
    image_array = np.asarray(image, dtype=np.float32)
    resized = resize_bilinear(image_array, 224, 224)
    input_tensor = (resized / 127.5) - 1.0
    input_tensor = np.expand_dims(input_tensor, axis=0).astype(np.float32)

    interpreter.set_tensor(INPUT_INDEX, input_tensor)
    interpreter.invoke()
    probabilities = interpreter.get_tensor(OUTPUT_INDEX)[0]

    predicted_index = int(np.argmax(probabilities))
    return {
        "predicted_label": CLASS_NAMES[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            CLASS_NAMES[i]: float(probabilities[i])
            for i in range(len(CLASS_NAMES))
        },
    }


def predict_image_bytes(image_bytes: bytes) -> dict:
    with Image.open(BytesIO(image_bytes)) as image:
        return predict_pil_image(image)


def predict_image(image_path: str) -> dict:
    # Retain a path-based helper for convenient local testing.
    with Image.open(image_path) as image:
        return predict_pil_image(image)
