# IntentClassifier Pro

IntentClassifier Pro is a Python 3.11 / FastAPI backend designed to compare two distinct intent-classification models on the CLINC150 dataset:
1. **Prompted LLM Baseline**: Uses `Qwen/Qwen2.5-0.5B-Instruct` on CPU with logprobs-based confidence scoring.
2. **LoRA Fine-Tuned Encoder**: A `distilbert-base-uncased` classifier with PEFT adapters trained in the background on the preprocessed dataset.

---

## Architecture & Configuration

### Environment Variables
The application requires the following environment variables (defined in `.env` or during runtime):
- `DATABASE_URL`: PostgreSQL connection string (Docker) or SQLite database path (Local Dev), e.g., `sqlite+aiosqlite:///d:/INTENTCLASSIFIER/data/dev.db`.
- `SECRET_KEY`: Private cryptographic key for session/auth token signing.
- `MODEL_PATH`: Directory location for checkpoints and tokenizer files.
- `API_KEYS`: Comma-separated list of accepted API keys.

---

## Local Development & Execution (Phase by Phase)

First, install the Python package requirements:
```bash
pip install -r backend/requirements.txt
```

### Phase 1: Database Setup & Migrations
To run database migrations locally on host (against SQLite):
```bash
# Set PYTHONPATH and database environment variables
$env:PYTHONPATH="d:\INTENTCLASSIFIER"
$env:DATABASE_URL="sqlite+aiosqlite:///d:/INTENTCLASSIFIER/data/dev.db"

# Execute Alembic migrations
cd backend
alembic upgrade head
```

### Phase 2: Preprocessing the Dataset
To preprocess the CLINC150 raw json dataset, run:
```bash
py backend/ml/preprocess.py
```
This cleans the dataset, persists the label maps `label2id.json` / `id2label.json`, and tokenizes data using HuggingFace `save_to_disk`. Subsequent runs are idempotent and fast.

### Phase 3: Prompting Baseline
To warm up the Qwen model and verify the prompt classifier:
```bash
# Start the FastAPI server locally
$env:DATABASE_URL="sqlite+aiosqlite:///d:/INTENTCLASSIFIER/data/dev.db"
$env:SECRET_KEY="devsecretkeychangeinprod"
$env:MODEL_PATH="checkpoints/"
py -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Then send a prediction request using the prompting model (see Curl Commands section).

### Phase 4: LoRA Fine-Tuning
To run a quick LoRA training smoke test:
```bash
py backend/ml/lora_train.py --epochs 0.001 --batch_size 2
```
This saves the adapter weights under `checkpoints/best_lora` and records the run in the database.

To trigger background training via HTTP:
```bash
curl -X POST http://localhost:8000/train/
```
Check training status using:
```bash
curl http://localhost:8000/train/status/{job_id}
```

### Phase 5: Evaluation & Metrics Compilation
To run the metrics and error analysis pipeline:
```bash
# Evaluate the prompting model
py backend/ml/metrics.py --model prompt --max_samples 10

# Evaluate the fine-tuned model
py backend/ml/metrics.py --model finetuned --max_samples 10
```
This computes metrics and error statistics, then persists them in the `evaluations` table.

---

## Full Stack Deployment (Docker Compose)

To build and spin up the complete API and database services:
```bash
docker-compose up --build
```
This automatically:
1. Provisions a PostgreSQL container.
2. Performs Alembic migrations on startup.
3. Pre-warms the Qwen prompted LLM.
4. Mounts directories for reports, logs, and checkpoints.

---

## API Endpoints & Example Curl Commands

### 1. Health Status
Verify API connection and model load statuses:
```bash
curl http://localhost:8000/health
```

### 2. Predict Intent
Query intent prediction for a single sentence:

**Prompted LLM**:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sentence": "what is my account balance?", "model": "prompt"}'
```

**LoRA Fine-Tuned Model**:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sentence": "transfer 50 dollars to savings", "model": "finetuned"}'
```

### 3. Compare Predictions (Prompt vs Finetuned)
Compare predictions side-by-side:
```bash
curl -X POST http://localhost:8000/compare \
  -H "Content-Type: application/json" \
  -d '{"sentence": "book a reservation for tonight"}'
```

### 4. Background Model Training
Initiate fine-tuning background job:
```bash
curl -X POST http://localhost:8000/train/
```

Check fine-tuning progress:
```bash
curl http://localhost:8000/train/status/<job_id>
```

### 5. Listing Evaluations & Reports
Retrieve latest evaluation performance:
```bash
curl http://localhost:8000/metrics
```

Retrieve confusion matrix:
```bash
curl http://localhost:8000/confusion-matrix?model=finetuned
```

Retrieve classification report details:
```bash
curl http://localhost:8000/classification-report?model=finetuned
```

### 6. Experiments Logs
List all historical training runs:
```bash
curl http://localhost:8000/experiments
```

### 7. Paginated Prediction History
Query logged prediction details:
```bash
curl "http://localhost:8000/history?limit=10&offset=0"
```
