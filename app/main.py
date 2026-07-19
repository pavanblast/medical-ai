from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
from io import BytesIO

from .inference import predict
from .schemas import PredictionResponse
from .core.logger import logger
from .core.config import settings

app = FastAPI(
    title="Medical AI",
    version=settings.MODEL_VERSION
)


@app.get("/")
def home():
    return {
        "message": "Medical AI API Running",
        "version": settings.MODEL_VERSION
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "loaded"
    }


@app.get("/ready")
def ready():
    return {
        "ready": True
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
async def classify(file: UploadFile = File(...)):

    # Check file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    # Read uploaded file
    contents = await file.read()

    # Validate file size
    if len(contents) > settings.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail="File size exceeds the maximum limit."
        )

    try:
        image = Image.open(BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    result = predict(image)

    logger.info(
        f"Prediction={result['prediction']} "
        f"Confidence={result['confidence']}"
    )

    return result