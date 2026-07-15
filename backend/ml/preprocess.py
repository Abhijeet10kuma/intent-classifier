import json
import sys
from pathlib import Path
from loguru import logger

# Add backend directory to sys.path to allow imports when running directly
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from backend.utils.config import settings

def clean_text(text: str) -> str:
    """
    Normalizes text by lowercasing and collapsing whitespace.
    """
    if text is None:
        return ""
    return " ".join(str(text).lower().split())

def clean_split(data_list, label2id=None):
    """
    Cleans raw dataset items by lowercasing and normalizing whitespace.
    Optionally maps text labels to integer IDs and deduplicates within the split.
    """
    cleaned = []
    seen = set()
    for item in data_list:
        if not item or len(item) < 2:
            continue
        text, label = item[0], item[1]
        if text is None or label is None:
            continue
        
        # Lowercase and normalize whitespace
        text_cleaned = clean_text(text)
        if not text_cleaned:
            continue
            
        # Deduplicate
        if text_cleaned in seen:
            continue
        seen.add(text_cleaned)
        
        row = {
            "text": text_cleaned,
            "label_name": str(label),
        }
        if label2id:
            row["label"] = label2id[str(label)]
        cleaned.append(row)
    return cleaned

def run_preprocessing(force: bool = False):
    processed_dir = settings.PROCESSED_DATA_DIR
    label2id_path = processed_dir / "label2id.json"
    id2label_path = processed_dir / "id2label.json"
    train_path = processed_dir / "train"
    val_path = processed_dir / "val"
    test_path = processed_dir / "test"

    # Idempotency check
    if not force and label2id_path.exists() and id2label_path.exists() and train_path.exists() and val_path.exists() and test_path.exists():
        logger.info("Processed dataset files already exist. Skipping preprocessing (idempotent).")
        return

    logger.info("Starting preprocessing pipeline...")

    # Define path to the raw dataset
    raw_dataset_path = settings.DATA_DIR.parent / "archive" / "data" / "data_oos_plus.json"
    if not raw_dataset_path.exists():
        logger.error(f"Raw dataset file not found at: {raw_dataset_path}")
        raise FileNotFoundError(f"Raw dataset file not found at: {raw_dataset_path}")

    logger.info(f"Loading raw dataset from {raw_dataset_path}")
    with open(raw_dataset_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # 1. Combine splits (in-domain + out-of-scope)
    raw_train = raw_data.get("train", []) + raw_data.get("oos_train", [])
    raw_val = raw_data.get("val", []) + raw_data.get("oos_val", [])
    raw_test = raw_data.get("test", []) + raw_data.get("oos_test", [])

    logger.info(f"Loaded raw sizes: Train={len(raw_train)}, Val={len(raw_val)}, Test={len(raw_test)}")

    # Clean text to determine the final label set
    temp_train = clean_split(raw_train)
    temp_val = clean_split(raw_val)
    temp_test = clean_split(raw_test)

    # Extract all unique labels
    unique_labels = set()
    for item in temp_train + temp_val + temp_test:
        unique_labels.add(item["label_name"])

    # Ensure 'oos' is present
    if "oos" not in unique_labels:
        unique_labels.add("oos")

    sorted_labels = sorted(list(unique_labels))
    logger.info(f"Detected {len(sorted_labels)} unique labels (including 'oos').")

    # Create label mappings
    label2id = {label: idx for idx, label in enumerate(sorted_labels)}
    id2label = {idx: label for idx, label in enumerate(sorted_labels)}

    # Ensure processed directory exists
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Save label mappings
    with open(label2id_path, "w", encoding="utf-8") as f:
        json.dump(label2id, f, indent=4)
    with open(id2label_path, "w", encoding="utf-8") as f:
        json.dump(id2label, f, indent=4)
    logger.info(f"Saved label mappings to {processed_dir}")

    # Map labels to ids
    train_data = clean_split(raw_train, label2id)
    val_data = clean_split(raw_val, label2id)
    test_data = clean_split(raw_test, label2id)

    logger.info(f"Cleaned/Deduplicated sizes: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")

    # Import datasets and transformers here
    from datasets import Dataset
    from transformers import AutoTokenizer

    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data)
    test_dataset = Dataset.from_list(test_data)

    logger.info(f"Loading tokenizer: {settings.model.base_lora_model}")
    tokenizer = AutoTokenizer.from_pretrained(settings.model.base_lora_model)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=512
        )

    logger.info("Tokenizing datasets...")
    train_dataset = train_dataset.map(tokenize_fn, batched=True)
    val_dataset = val_dataset.map(tokenize_fn, batched=True)
    test_dataset = test_dataset.map(tokenize_fn, batched=True)

    # Save processed datasets to disk
    logger.info("Saving processed datasets to disk...")
    train_dataset.save_to_disk(str(train_path))
    val_dataset.save_to_disk(str(val_path))
    test_dataset.save_to_disk(str(test_path))

    logger.info("Preprocessing pipeline completed successfully!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess CLINC150 dataset")
    parser.add_argument("--force", action="store_true", help="Force preprocessing pipeline to run again")
    args = parser.parse_args()

    run_preprocessing(force=args.force)
