import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import psutil
from loguru import logger
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, precision_recall_curve

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from backend.utils.config import settings
from backend.database.connection import async_session
from backend.database.models import Evaluation
from backend.services.prompt_engine import get_prompt_engine, init_prompt_model
from backend.services.inference import get_inference_engine
from backend.ml.error_analysis import compute_error_analysis

async def save_evaluation_to_db(model_name: str, metrics: dict, conf_matrix: list, report: dict, error_analysis: dict, latency: float, memory: float):
    """
    Saves the full evaluation metrics, confusion matrix, classification report,
    and error analysis results into the evaluations database table.
    """
    logger.info(f"Saving evaluation results for '{model_name}' to database...")
    async with async_session() as session:
        try:
            evaluation = Evaluation(
                model_name=model_name,
                accuracy=metrics["accuracy"],
                precision=metrics["precision"],
                recall=metrics["recall"],
                f1=metrics["f1"],
                latency=latency,
                memory_usage=memory,
                confusion_matrix=conf_matrix,
                classification_report=report,
                error_analysis=error_analysis
            )
            session.add(evaluation)
            await session.commit()
            logger.info(f"Successfully saved evaluation row for '{model_name}'.")
        except Exception as e:
            logger.error(f"Failed to save evaluation to database: {e}")
            await session.rollback()
            raise

def run_evaluation(model_type: str, max_samples: int = None):
    """
    Runs model evaluation on the test split.
    Calculates accuracy, precision, recall, F1, latency (p50/p95), top-k accuracy,
    and generates the confusion matrix and error analysis summaries.
    """
    logger.info(f"Starting evaluation run for model type: '{model_type}'")
    processed_dir = settings.PROCESSED_DATA_DIR
    
    # 1. Load label mapping
    label2id_path = processed_dir / "label2id.json"
    if not label2id_path.exists():
        raise FileNotFoundError(f"Label mapping file not found at: {label2id_path}")
    with open(label2id_path, "r", encoding="utf-8") as f:
        label2id = json.load(f)
    all_intents = sorted(list(label2id.keys()))
    
    # 2. Load test dataset
    test_path = processed_dir / "test"
    if not test_path.exists():
        raise FileNotFoundError(f"Test split not found at: {test_path}")
        
    from datasets import load_from_disk
    test_dataset = load_from_disk(str(test_path))
    
    if max_samples:
        logger.info(f"Slicing test split to first {max_samples} samples for evaluation.")
        test_dataset = test_dataset.select(range(min(len(test_dataset), max_samples)))
        
    sentences = test_dataset["text"]
    true_labels = test_dataset["label_name"]
    
    # 3. Load model wrapper
    if model_type == "prompt":
        init_prompt_model()
        engine = get_prompt_engine()
    elif model_type == "finetuned":
        engine = get_inference_engine()
        if not engine.is_loaded:
            # Run async load inside loop
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import nest_asyncio
                nest_asyncio.apply()
            loop.run_until_complete(engine.load_model())
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    # 4. Perform evaluation loop
    predictions = []
    confidences = []
    latencies = []
    memories = []
    probs_list = []
    top_5_correct = 0
    
    logger.info(f"Executing predictions on {len(sentences)} test sentences...")
    
    process = psutil.Process(os.getpid())
    
    for idx, (sent, true_label) in enumerate(zip(sentences, true_labels)):
        t0 = time.time()
        
        if model_type == "finetuned":
            import torch
            inputs = engine.tokenizer(sent, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                outputs = engine.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
                
            pred_idx = np.argmax(probs)
            pred_label = engine.id2label[pred_idx]
            confidence = probs[pred_idx]
            probs_list.append(probs)
            
            # Top-5 accuracy calculation
            top_5_indices = np.argsort(probs)[-5:]
            true_idx = label2id[true_label]
            if true_idx in top_5_indices:
                top_5_correct += 1
                
        else:
            # Prompt model prediction
            pred_res = engine.predict(sent)
            pred_label = pred_res["predicted_intent"]
            confidence = pred_res["confidence"]
            
            # For generative LLMs, approximate class probabilities
            probs = np.ones(len(all_intents)) * ((1.0 - confidence) / max(1, len(all_intents) - 1))
            pred_idx = label2id.get(pred_label, 0)
            probs[pred_idx] = confidence
            probs_list.append(probs)
            
            # Prompt model is generative, top-5 accuracy equals top-1 accuracy
            if pred_label == true_label:
                top_5_correct += 1
                
        latency = (time.time() - t0) * 1000  # in ms
        
        predictions.append(pred_label)
        confidences.append(confidence)
        latencies.append(latency)
        
        memories.append(process.memory_info().rss / (1024 * 1024))
        
        if (idx + 1) % 10 == 0:
            logger.info(f"Processed {idx + 1}/{len(sentences)} samples...")

    # 5. Compute core metrics
    latencies_arr = np.array(latencies)
    p50_latency = np.percentile(latencies_arr, 50)
    p95_latency = np.percentile(latencies_arr, 95)
    mean_latency = np.mean(latencies_arr)
    max_memory = np.max(memories)
    
    report = classification_report(
        true_labels,
        predictions,
        labels=all_intents,
        output_dict=True,
        zero_division=0
    )
    
    accuracy = report["accuracy"]
    precision = report["macro avg"]["precision"]
    recall = report["macro avg"]["recall"]
    f1 = report["macro avg"]["f1-score"]
    top_k_acc = top_5_correct / len(sentences)
    
    summary_metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "top_k_accuracy": top_k_acc
    }
    
    logger.info(f"Summary metrics: Acc={accuracy:.4f}, Prec={precision:.4f}, Rec={recall:.4f}, F1={f1:.4f}, Top-5 Acc={top_k_acc:.4f}")
    logger.info(f"Latency profile (ms): p50={p50_latency:.2f}, p95={p95_latency:.2f}, mean={mean_latency:.2f}")
    
    # 6. Generate confusion matrix list
    cm = confusion_matrix(true_labels, predictions, labels=all_intents).tolist()
    
    # 7. Compute error analysis (includes semantic similarity clustering)
    err_analysis = compute_error_analysis(sentences, true_labels, predictions, confidences)
    err_analysis["p50_latency_ms"] = float(p50_latency)
    err_analysis["p95_latency_ms"] = float(p95_latency)
    err_analysis["top_k_accuracy"] = float(top_k_acc)
    
    # 8. Compute and save ROC and PR curves (stretch goal 1)
    logger.info("Computing micro-average ROC and Precision-Recall curves...")
    true_binary = np.zeros((len(true_labels), len(all_intents)))
    for i, true_label in enumerate(true_labels):
        true_binary[i, label2id[true_label]] = 1.0
        
    probs_binary = np.array(probs_list)
    
    fpr, tpr, _ = roc_curve(true_binary.ravel(), probs_binary.ravel())
    pr_precision, pr_recall, _ = precision_recall_curve(true_binary.ravel(), probs_binary.ravel())
    
    # Downsample points to keep report JSON small (~100 points)
    step_roc = max(1, len(fpr) // 100)
    step_pr = max(1, len(pr_precision) // 100)
    
    roc_points = [{"fpr": float(f), "tpr": float(t)} for f, t in zip(fpr[::step_roc], tpr[::step_roc])]
    pr_points = [{"precision": float(p), "recall": float(r)} for p, r in zip(pr_precision[::step_pr], pr_recall[::step_pr])]
    
    curves_data = {
        "model_name": model_type,
        "roc_curve": roc_points,
        "precision_recall_curve": pr_points
    }
    
    reports_dir = settings.DATA_DIR.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    curves_path = reports_dir / f"curves_{model_type}.json"
    with open(curves_path, "w", encoding="utf-8") as f:
        json.dump(curves_data, f)
    logger.info(f"Saved ROC/PR curves to: {curves_path}")
    
    # 9. Optional W&B Logging (stretch goal 3)
    if settings.training.wandb_enabled:
        try:
            import wandb
            logger.info("Initializing Weights & Biases experiment logging...")
            wandb.init(
                project="intent-classifier-pro",
                name=f"eval_{model_type}_{int(time.time())}",
                config=summary_metrics
            )
            wandb.log(summary_metrics)
            wandb.finish()
        except Exception as e:
            logger.warning(f"Failed to log evaluation run to W&B: {e}")

    # 10. Save results to database
    loop = asyncio.get_event_loop()
    if loop.is_running():
        import nest_asyncio
        nest_asyncio.apply()
        
    loop.run_until_complete(
        save_evaluation_to_db(
            model_name=model_type,
            metrics=summary_metrics,
            conf_matrix=cm,
            report=report,
            error_analysis=err_analysis,
            latency=float(mean_latency),
            memory=float(max_memory)
        )
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Intent Classification Model")
    parser.add_argument("--model", type=str, required=True, choices=["prompt", "finetuned"], help="Model to evaluate")
    parser.add_argument("--max_samples", type=int, default=None, help="Cap test samples for quick evaluation check")
    args = parser.parse_args()
    
    run_evaluation(model_type=args.model, max_samples=args.max_samples)
