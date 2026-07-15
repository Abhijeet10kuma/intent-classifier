import os
import psutil
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from loguru import logger

from backend.database.connection import get_db
from backend.database.models import Prediction
from backend.api.models import (
    PredictRequest,
    PredictResponse,
    CompareRequest,
    CompareResponse,
    CompareModelResponse,
    HistoryResponse,
    PredictionHistoryItem
)
from backend.services.prompt_engine import get_prompt_engine
from backend.services.inference import get_inference_engine

router = APIRouter(tags=["prediction"])

@router.post("/predict", response_model=PredictResponse)
async def predict_intent(request: PredictRequest, db: AsyncSession = Depends(get_db)):
    """
    Predicts the intent of a given sentence using either prompt-based LLM or fine-tuned LoRA model.
    Logs prediction metrics and saves the result to the predictions database.
    """
    if request.model not in ["prompt", "finetuned"]:
        raise HTTPException(
            status_code=400,
            detail=f"Model type '{request.model}' is not supported. Use 'prompt' or 'finetuned'."
        )
        
    prompt_tokens = 0
    completion_tokens = 0
    
    if request.model == "prompt":
        engine = get_prompt_engine()
        if not engine.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Prompt model is not fully loaded yet. Please try again in a moment."
            )
        try:
            result = engine.predict(request.sentence)
            prompt_tokens = result["prompt_tokens"]
            completion_tokens = result["completion_tokens"]
        except Exception as e:
            logger.error(f"Inference error during prompt prediction: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Prompt inference error: {str(e)}"
            )
            
    elif request.model == "finetuned":
        engine = get_inference_engine()
        # Lazily load adapter on first request if not cached
        if not engine.is_loaded:
            try:
                await engine.load_model()
            except Exception as e:
                logger.error(f"Failed to load fine-tuned model checkpoint: {e}")
                raise HTTPException(
                    status_code=503,
                    detail=f"Fine-tuned model checkpoint not loaded or trained yet: {str(e)}"
                )
        try:
            inference_result = engine.predict(request.sentence)
            # Standard token count for user query in encoder tokenizer
            prompt_tokens = len(engine.tokenizer.encode(request.sentence))
            completion_tokens = 0
            
            result = {
                "predicted_intent": inference_result["predicted_intent"],
                "confidence": inference_result["confidence"],
                "latency_ms": inference_result["latency_ms"],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens
            }
        except Exception as e:
            logger.error(f"Inference error during finetuned prediction: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Fine-tuned inference error: {str(e)}"
            )
            
    # Measure memory usage
    try:
        process = psutil.Process(os.getpid())
        memory_usage_mb = process.memory_info().rss / (1024 * 1024)
    except Exception as e:
        logger.warning(f"Could not retrieve memory usage: {e}")
        memory_usage_mb = 0.0
        
    # Log prediction metadata as structured JSON
    logger.info(
        "Intent Prediction Event Logged",
        extra={
            "sentence": request.sentence,
            "prediction": result["predicted_intent"],
            "confidence": result["confidence"],
            "latency_ms": result["latency_ms"],
            "model": request.model,
            "memory_usage_mb": round(memory_usage_mb, 2)
        }
    )
    
    # Save prediction row to predictions database
    try:
        db_prediction = Prediction(
            sentence=request.sentence,
            predicted_intent=result["predicted_intent"],
            true_intent=None,
            model_used=request.model,
            confidence=result["confidence"],
            latency=result["latency_ms"],
            tokens=prompt_tokens + completion_tokens
        )
        db.add(db_prediction)
        await db.commit()
    except Exception as e:
        logger.error(f"Failed to persist prediction in database: {e}")
        await db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Database write failed: {str(e)}"
        )
        
    return PredictResponse(
        predicted_intent=result["predicted_intent"],
        confidence=result["confidence"],
        latency_ms=result["latency_ms"],
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens
    )

@router.post("/compare", response_model=CompareResponse)
async def compare_predictions(request: CompareRequest, db: AsyncSession = Depends(get_db)):
    """
    Evaluates both 'prompt' and 'finetuned' models on the same input sentence.
    Persists prediction logs for both models in the database and returns side-by-side results.
    """
    # 1. Query Prompt Model
    prompt_engine = get_prompt_engine()
    if not prompt_engine.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Prompt model is not fully loaded yet."
        )
    try:
        prompt_res = prompt_engine.predict(request.sentence)
    except Exception as e:
        logger.error(f"Prompt inference failed during compare: {e}")
        raise HTTPException(status_code=500, detail=f"Prompt model failed: {e}")

    # 2. Query Fine-tuned Model
    finetuned_engine = get_inference_engine()
    if not finetuned_engine.is_loaded:
        try:
            await finetuned_engine.load_model()
        except Exception as e:
            logger.error(f"Finetuned model load failed during compare: {e}")
            raise HTTPException(status_code=503, detail=f"Finetuned model load failed: {e}")
    try:
        finetuned_res = finetuned_engine.predict(request.sentence)
    except Exception as e:
        logger.error(f"Finetuned inference failed during compare: {e}")
        raise HTTPException(status_code=500, detail=f"Finetuned model failed: {e}")

    # 3. Save both prediction records to database
    try:
        prompt_db = Prediction(
            sentence=request.sentence,
            predicted_intent=prompt_res["predicted_intent"],
            true_intent=None,
            model_used="prompt",
            confidence=prompt_res["confidence"],
            latency=prompt_res["latency_ms"],
            tokens=prompt_res["prompt_tokens"] + prompt_res["completion_tokens"]
        )
        finetuned_tokens = len(finetuned_engine.tokenizer.encode(request.sentence))
        finetuned_db = Prediction(
            sentence=request.sentence,
            predicted_intent=finetuned_res["predicted_intent"],
            true_intent=None,
            model_used="finetuned",
            confidence=finetuned_res["confidence"],
            latency=finetuned_res["latency_ms"],
            tokens=finetuned_tokens
        )
        db.add(prompt_db)
        db.add(finetuned_db)
        await db.commit()
    except Exception as e:
        logger.error(f"Compare predictions DB write failed: {e}")
        await db.rollback()

    match_flag = (prompt_res["predicted_intent"] == finetuned_res["predicted_intent"])

    return CompareResponse(
        sentence=request.sentence,
        prompt=CompareModelResponse(
            predicted_intent=prompt_res["predicted_intent"],
            confidence=prompt_res["confidence"],
            latency_ms=prompt_res["latency_ms"]
        ),
        finetuned=CompareModelResponse(
            predicted_intent=finetuned_res["predicted_intent"],
            confidence=finetuned_res["confidence"],
            latency_ms=finetuned_res["latency_ms"]
        ),
        match=match_flag
    )

@router.get("/history", response_model=HistoryResponse)
async def get_prediction_history(
    limit: int = Query(50, ge=1, le=100, description="Number of results to return (max 100)"),
    offset: int = Query(0, ge=0, description="Number of results to offset/skip"),
    db: AsyncSession = Depends(get_db)
):
    """
    Returns a paginated log of prior prediction requests stored in the predictions database.
    """
    try:
        # Get total predictions count
        total_result = await db.execute(select(func.count(Prediction.id)))
        total = total_result.scalar() or 0

        # Get list of predictions
        result = await db.execute(
            select(Prediction)
            .order_by(Prediction.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        predictions = result.scalars().all()
        
        # Map SQLAlchemy models to Pydantic items
        history_items = [
            PredictionHistoryItem(
                id=pred.id,
                sentence=pred.sentence,
                predicted_intent=pred.predicted_intent,
                true_intent=pred.true_intent,
                model_used=pred.model_used,
                confidence=pred.confidence,
                latency=pred.latency,
                tokens=pred.tokens,
                created_at=pred.created_at
            )
            for pred in predictions
        ]
        
        return HistoryResponse(
            total=total,
            limit=limit,
            offset=offset,
            predictions=history_items
        )
    except Exception as e:
        logger.error(f"Failed to query prediction history: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Database query failed: {str(e)}"
        )
