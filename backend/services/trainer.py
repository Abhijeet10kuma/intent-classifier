import time
from typing import Dict, Any
from loguru import logger

# In-memory database to store background training job states
training_jobs: Dict[str, Dict[str, Any]] = {}

def run_training_task(
    job_id: str,
    learning_rate: float = None,
    batch_size: int = None,
    epochs: int = None,
    lora_rank: int = None
) -> None:
    """
    Executes the LoRA fine-tuning training job.
    Catches errors and updates the global job status map accordingly.
    """
    training_jobs[job_id] = {
        "job_id": job_id,
        "status": "running",
        "start_time": time.time(),
        "end_time": None,
        "error": None,
        "checkpoint": None
    }
    
    logger.info(f"Background training task {job_id} starting execution.")
    
    try:
        # Import lazily to avoid top-level ImportError on serverless (e.g., Vercel)
        try:
            from backend.ml.lora_train import run_lora_training
        except ImportError as e:
            logger.error(f"Cannot import run_lora_training (ML libraries not installed): {e}")
            training_jobs[job_id]["status"] = "failed"
            training_jobs[job_id]["end_time"] = time.time()
            training_jobs[job_id]["error"] = "Machine learning libraries (torch/transformers) are not installed on this server instance (serverless Vercel deployment)."
            return

        # Run the training pipeline
        best_checkpoint = run_lora_training(
            learning_rate=learning_rate,
            batch_size=batch_size,
            epochs=epochs,
            lora_rank=lora_rank
        )
        
        training_jobs[job_id]["status"] = "completed"
        training_jobs[job_id]["end_time"] = time.time()
        training_jobs[job_id]["checkpoint"] = best_checkpoint
        
        duration = training_jobs[job_id]["end_time"] - training_jobs[job_id]["start_time"]
        logger.info(f"Background training task {job_id} completed successfully in {duration:.2f}s.")
        
    except Exception as e:
        training_jobs[job_id]["status"] = "failed"
        training_jobs[job_id]["end_time"] = time.time()
        training_jobs[job_id]["error"] = str(e)
        
        logger.error(f"Background training task {job_id} failed with error: {e}")
