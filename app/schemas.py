from pydantic import BaseModel

class PredictionResponse(BaseModel):

    prediction: str

    confidence: float

    processing_time_ms: float

    model_version: str