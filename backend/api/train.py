import uuid
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from backend.services.trainer import run_training_task, training_jobs

router = APIRouter(prefix="/train", tags=["training"])

class TrainRequest(BaseModel):
    learning_rate: float = Field(default=None, description="Learning rate for LoRA fine-tuning.")
    batch_size: int = Field(default=None, description="Batch size per device.")
    epochs: int = Field(default=None, description="Number of training epochs.")
    lora_rank: int = Field(default=None, description="Rank (r) parameter for LoRA.")

@router.post("/")
async def start_training(request: TrainRequest, background_tasks: BackgroundTasks):
    """
    Kicks off a LoRA fine-tuning training job in the background with optional hyperparameter overrides.
    Returns the job_id immediately so the caller doesn't wait for execution.
    """
    job_id = str(uuid.uuid4())
    
    # Register and start the background task
    background_tasks.add_task(
        run_training_task,
        job_id,
        learning_rate=request.learning_rate,
        batch_size=request.batch_size,
        epochs=request.epochs,
        lora_rank=request.lora_rank
    )
    
    return {
        "job_id": job_id,
        "status": "started",
        "message": "Model training has been initiated in the background."
    }

@router.get("/status/{job_id}")
async def get_training_status(job_id: str):
    """
    Fetches the running status and metadata of the specified training job.
    """
    if job_id not in training_jobs:
        raise HTTPException(
            status_code=404,
            detail=f"Training job with id '{job_id}' was not found."
        )
    return training_jobs[job_id]
