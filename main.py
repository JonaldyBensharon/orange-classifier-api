import logging
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from model.inference import predict_image_bytes

logger = logging.getLogger("orange-api")
MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MODEL_VERSION = "v1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Importing model.inference initializes the LiteRT interpreter and allocates
    # its tensors once per API process before the service accepts requests.
    logger.info("Orange classification TFLite model is ready.")
    yield


app = FastAPI(
    title="Orange Condition Classification API",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


def error_response(code: str, message: str, status_code: int):
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return error_response(
        "INVALID_REQUEST",
        "Request tidak valid. Kirim satu gambar pada field 'file'.",
        400,
    )


@app.get("/health")
def health():
    return {"status": "ok", "modelVersion": MODEL_VERSION}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail={"code": "FILE_REQUIRED", "message": "File gambar wajib dikirim."},
        )

    try:
        content = await file.read(MAX_IMAGE_BYTES + 1)
    finally:
        await file.close()

    if not content:
        raise HTTPException(
            status_code=400,
            detail={"code": "EMPTY_FILE", "message": "File gambar kosong."},
        )

    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "FILE_TOO_LARGE",
                "message": "Ukuran gambar maksimal 10 MB.",
            },
        )

    try:
        with Image.open(BytesIO(content)) as image:
            image_format = image.format
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=422,
            detail={
                "code": "INVALID_IMAGE",
                "message": "File tidak dapat dibaca sebagai gambar yang valid.",
            },
        )

    if image_format not in ALLOWED_FORMATS:
        raise HTTPException(
            status_code=415,
            detail={
                "code": "UNSUPPORTED_IMAGE_FORMAT",
                "message": "Format yang didukung: JPEG, PNG, dan WEBP.",
            },
        )

    try:
        result = predict_image_bytes(content)
    except Exception:
        logger.exception("Model inference failed.")
        raise HTTPException(
            status_code=500,
            detail={
                "code": "INFERENCE_FAILED",
                "message": "Terjadi kesalahan saat melakukan klasifikasi.",
            },
        )

    return {
        "kategori": result["predicted_label"],
        "confidence": result["confidence"],
        "modelVersion": MODEL_VERSION,
    }


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    detail = exc.detail
    if isinstance(detail, dict) and "code" in detail:
        return error_response(detail["code"], detail["message"], exc.status_code)
    return error_response("HTTP_ERROR", str(detail), exc.status_code)


@app.exception_handler(Exception)
async def unexpected_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled API error.")
    return error_response(
        "INTERNAL_SERVER_ERROR",
        "Terjadi kesalahan internal pada server.",
        500,
    )
