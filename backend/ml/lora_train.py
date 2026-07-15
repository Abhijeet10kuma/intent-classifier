import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any
import torch
import numpy as np
from loguru import logger
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    DataCollatorWithPadding
)
from datasets import load_from_disk
from peft import get_peft_model, LoraConfig, TaskType

# Add project root to sys.path to allow imports
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from backend.utils.config import settings
from backend.database.connection import async_session
from backend.database.models import Experiment, ModelTable

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    acc = accuracy_score(labels, predictions)
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

async def save_results_to_db(hyperparams: dict, training_time: float, checkpoint_path: str):
    """
    Saves the training metadata to the experiments table and updates the models table.
    Deactivates any previous active finetuned model records.
    """
    logger.info("Writing training experiment results to database...")
    async with async_session() as session:
        try:
            # 1. Archive old active finetuned models to status='inactive'
            from sqlalchemy import update
            await session.execute(
                update(ModelTable)
                .where(ModelTable.model_name == "finetuned")
                .where(ModelTable.status == "active")
                .values(status="inactive")
            )
            
            # 2. Log training experiment hyperparams
            experiment = Experiment(
                experiment_name=f"lora_distilbert_{int(time.time())}",
                learning_rate=hyperparams["learning_rate"],
                batch_size=hyperparams["batch_size"],
                epochs=hyperparams["epochs"],
                lora_rank=hyperparams["lora_rank"],
                dropout=hyperparams["dropout"],
                optimizer=hyperparams["optimizer"],
                scheduler=hyperparams["scheduler"],
                training_time=training_time,
                checkpoint=checkpoint_path
            )
            session.add(experiment)
            
            # 3. Add new active model checkpoint reference
            model_entry = ModelTable(
                model_name="finetuned",
                version="1.0.0",
                training_dataset="CLINC150",
                checkpoint_path=checkpoint_path,
                status="active"
            )
            session.add(model_entry)
            
            await session.commit()
            logger.info("Successfully updated database experiments and models tables.")
        except Exception as e:
            logger.error(f"Error persisting training metadata to DB: {e}")
            await session.rollback()
            raise

def run_lora_training(
    learning_rate: float = None,
    batch_size: int = None,
    epochs: int = None,
    lora_rank: int = None
) -> str:
    """
    Main training pipeline: loads preprocessed data, applies LoRA, trains model, 
    saves checkpoint, and logs results in the database.
    """
    start_time = time.time()
    logger.info("Starting LoRA fine-tuning training job...")
    
    # 1. Paths verification
    processed_dir = settings.PROCESSED_DATA_DIR
    label2id_path = processed_dir / "label2id.json"
    
    if not label2id_path.exists():
        raise FileNotFoundError(f"Label mapping file not found at: {label2id_path}")
        
    with open(label2id_path, "r", encoding="utf-8") as f:
        label2id = json.load(f)
    num_labels = len(label2id)
    
    train_path = processed_dir / "train"
    val_path = processed_dir / "val"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Preprocessed splits not found. Run preprocessing first.")
        
    logger.info("Loading preprocessed dataset splits from disk...")
    train_dataset = load_from_disk(str(train_path))
    val_dataset = load_from_disk(str(val_path))
    
    # 2. Instantiate base classification model
    base_model_name = settings.model.base_lora_model
    logger.info(f"Loading base classification model: {base_model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name,
        num_labels=num_labels
    )
    
    # 3. Configure LoRA parameters
    target_modules = ["q_lin", "v_lin"] if "distilbert" in base_model_name.lower() else ["query", "value"]
    logger.info(f"Configuring LoRA. Target modules: {target_modules}")
    
    selected_r = lora_rank if lora_rank is not None else settings.training.lora_rank
    selected_alpha = selected_r * 2
    
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=selected_r,
        lora_alpha=selected_alpha,
        lora_dropout=settings.training.dropout,
        target_modules=target_modules,
        bias="none"
    )
    
    model = get_peft_model(base_model, peft_config)
    model.print_trainable_parameters()
    
    # 4. Set up output directory
    checkpoint_dir = settings.DATA_DIR.parent / "checkpoints" / "lora"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_dir = settings.DATA_DIR.parent / "checkpoints" / "best_lora"
    best_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # 5. Define Trainer arguments
    selected_lr = learning_rate if learning_rate is not None else settings.training.learning_rate
    selected_batch_size = batch_size if batch_size is not None else settings.training.batch_size
    selected_epochs = epochs if epochs is not None else settings.training.epochs
    
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        learning_rate=selected_lr,
        per_device_train_batch_size=selected_batch_size,
        per_device_eval_batch_size=selected_batch_size,
        num_train_epochs=selected_epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        gradient_accumulation_steps=settings.training.gradient_accumulation_steps,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        save_total_limit=1,
        disable_tqdm=True,  # Disable progress bar for clean server logging
        report_to="none"
    )
    
    # 6. Initialize HF Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=settings.training.patience)]
    )
    
    logger.info("Beginning model training...")
    trainer.train()
    
    # 7. Save best adapter weights
    logger.info(f"Saving best model adapter weights to: {best_checkpoint_dir}")
    trainer.save_model(str(best_checkpoint_dir))
    
    # Save label mappings in adapter directory for portability
    with open(best_checkpoint_dir / "label2id.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f)
        
    duration = time.time() - start_time
    logger.info(f"Training completed in {duration:.2f} seconds.")
    
    # 8. Record to PostgreSQL database
    hyperparams = {
        "learning_rate": selected_lr,
        "batch_size": selected_batch_size,
        "epochs": selected_epochs,
        "lora_rank": selected_r,
        "dropout": settings.training.dropout,
        "optimizer": settings.training.optimizer,
        "scheduler": settings.training.scheduler
    }
    
    checkpoint_rel_path = "checkpoints/best_lora"
    
    # Run database write asynchronously inside a new event loop
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
    if loop.is_running():
        # Schedule task if loop is running
        asyncio.ensure_future(save_results_to_db(hyperparams, duration, checkpoint_rel_path))
    else:
        loop.run_until_complete(save_results_to_db(hyperparams, duration, checkpoint_rel_path))
        
    return str(best_checkpoint_dir)

if __name__ == "__main__":
    run_lora_training()
