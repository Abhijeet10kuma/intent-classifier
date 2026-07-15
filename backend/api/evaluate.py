from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List, Dict, Any, Optional
import json

from backend.utils.config import settings
from backend.database.connection import get_db
from backend.database.models import Evaluation

router = APIRouter(tags=["evaluation"])

@router.get("/metrics")
async def get_latest_metrics(db: AsyncSession = Depends(get_db)) -> List[Dict[str, Any]]:
    """
    Returns the latest accuracy, precision, recall, F1, latency, and memory metrics
    for both 'prompt' and 'finetuned' models from the evaluations table.
    """
    latest_metrics = []
    for model_name in ["prompt", "finetuned"]:
        result = await db.execute(
            select(Evaluation)
            .where(Evaluation.model_name == model_name)
            .order_by(Evaluation.created_at.desc())
            .limit(1)
        )
        eval_record = result.scalars().first()
        if eval_record:
            # Map top_k_accuracy if present in error_analysis dict
            top_k_acc = None
            if eval_record.error_analysis and "top_k_accuracy" in eval_record.error_analysis:
                top_k_acc = eval_record.error_analysis["top_k_accuracy"]
                
            latest_metrics.append({
                "model_name": eval_record.model_name,
                "accuracy": eval_record.accuracy,
                "precision": eval_record.precision,
                "recall": eval_record.recall,
                "f1": eval_record.f1,
                "top_k_accuracy": top_k_acc,
                "latency_ms": eval_record.latency,
                "memory_usage_mb": eval_record.memory_usage,
                "created_at": eval_record.created_at
            })
            
    return latest_metrics

@router.get("/confusion-matrix")
async def get_confusion_matrix(
    model: str = Query(..., description="Model type ('prompt' or 'finetuned')"),
    db: AsyncSession = Depends(get_db)
) -> List[List[int]]:
    """
    Returns the latest stored confusion matrix for the specified model.
    """
    if model not in ["prompt", "finetuned"]:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' is not supported. Use 'prompt' or 'finetuned'."
        )
        
    result = await db.execute(
        select(Evaluation.confusion_matrix)
        .where(Evaluation.model_name == model)
        .order_by(Evaluation.created_at.desc())
        .limit(1)
    )
    cm = result.scalars().first()
    if cm is None:
        raise HTTPException(
            status_code=404,
            detail=f"No confusion matrix found for model '{model}'. Run evaluation first."
        )
    return cm

@router.get("/classification-report")
async def get_classification_report(
    model: str = Query(..., description="Model type ('prompt' or 'finetuned')"),
    db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """
    Returns the latest stored classification report for the specified model.
    """
    if model not in ["prompt", "finetuned"]:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' is not supported. Use 'prompt' or 'finetuned'."
        )
        
    result = await db.execute(
        select(Evaluation.classification_report)
        .where(Evaluation.model_name == model)
        .order_by(Evaluation.created_at.desc())
        .limit(1)
    )
    report = result.scalars().first()
    if report is None:
        raise HTTPException(
            status_code=404,
            detail=f"No classification report found for model '{model}'. Run evaluation first."
        )
    return report

from backend.database.models import Experiment

@router.get("/experiments")
async def get_experiments(db: AsyncSession = Depends(get_db)) -> List[Dict[str, Any]]:
    """
    Returns all fine-tuning training experiment runs registered in the experiments table.
    """
    try:
        from loguru import logger
        result = await db.execute(
            select(Experiment)
            .order_by(Experiment.created_at.desc())
        )
        experiments = result.scalars().all()
        return [
            {
                "id": exp.id,
                "experiment_name": exp.experiment_name,
                "learning_rate": exp.learning_rate,
                "batch_size": exp.batch_size,
                "epochs": exp.epochs,
                "lora_rank": exp.lora_rank,
                "dropout": exp.dropout,
                "optimizer": exp.optimizer,
                "scheduler": exp.scheduler,
                "training_time": exp.training_time,
                "checkpoint": exp.checkpoint,
                "created_at": exp.created_at
            }
            for exp in experiments
        ]
    except Exception as e:
        logger.error(f"Failed to fetch experiments history: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Database query failed: {str(e)}"
        )

@router.get("/curves")
async def get_roc_pr_curves(
    model: str = Query(..., description="Model type ('prompt' or 'finetuned')")
) -> Dict[str, Any]:
    """
    Returns the precomputed ROC and Precision-Recall curve coordinates for the specified model.
    """
    if model not in ["prompt", "finetuned"]:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' is not supported. Use 'prompt' or 'finetuned'."
        )
        
    reports_dir = settings.DATA_DIR.parent / "reports"
    curves_path = reports_dir / f"curves_{model}.json"
    
    if not curves_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"ROC/PR curves report not found for model '{model}'. Run evaluation first."
        )
        
    try:
        with open(curves_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read curves report file: {str(e)}"
        )
