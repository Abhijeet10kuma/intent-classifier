from pydantic import BaseModel, Field

class HealthResponse(BaseModel):
    status: str = Field(..., description="Overall health status of the API")
    database: str = Field(..., description="Connectivity status of the database ('connected' or 'disconnected')")
    models_loaded: bool = Field(False, description="Flag indicating if the ML models are fully loaded and ready")

class PredictRequest(BaseModel):
    sentence: str = Field(..., description="The sentence to classify the intent for", min_length=1)
    model: str = Field("prompt", description="Model to use for prediction ('prompt' or 'lora')")

class PredictResponse(BaseModel):
    predicted_intent: str = Field(..., description="The predicted intent label")
    confidence: float = Field(..., description="The prediction confidence score between 0.0 and 1.0")
    latency_ms: float = Field(..., description="The prediction execution latency in milliseconds")
    prompt_tokens: int = Field(..., description="Number of tokens in the input prompt")
    completion_tokens: int = Field(..., description="Number of tokens in the generated completion")
from datetime import datetime
from typing import List, Optional

class CompareRequest(BaseModel):
    sentence: str = Field(..., description="The sentence to compare predictions on", min_length=1)

class CompareModelResponse(BaseModel):
    predicted_intent: str = Field(..., description="Predicted intent label")
    confidence: float = Field(..., description="Confidence score")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")

class CompareResponse(BaseModel):
    sentence: str = Field(..., description="Input sentence evaluated")
    prompt: CompareModelResponse = Field(..., description="Prompt model prediction details")
    finetuned: CompareModelResponse = Field(..., description="Finetuned model prediction details")
    match: bool = Field(..., description="True if both models predicted the same intent")

class PredictionHistoryItem(BaseModel):
    id: int = Field(..., description="Prediction ID")
    sentence: str = Field(..., description="Input sentence predicted")
    predicted_intent: str = Field(..., description="Predicted intent label")
    true_intent: Optional[str] = Field(None, description="Ground truth intent label if annotated")
    model_used: str = Field(..., description="Model identifier ('prompt' or 'finetuned')")
    confidence: float = Field(..., description="Confidence score")
    latency: float = Field(..., description="Inference latency in milliseconds")
    tokens: Optional[int] = Field(None, description="Number of tokens processed")
    created_at: datetime = Field(..., description="Timestamp of prediction")

    class Config:
        from_attributes = True

class HistoryResponse(BaseModel):
    total: int = Field(..., description="Total prediction records in DB")
    limit: int = Field(..., description="Maximum items returned")
    offset: int = Field(..., description="Offset index for pagination")
    predictions: List[PredictionHistoryItem] = Field(..., description="Paginated prediction log items")
