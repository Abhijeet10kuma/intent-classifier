import pytest
from unittest.mock import patch, MagicMock, AsyncMock

def test_predict_prompt_happy_path(client):
    """Test POST /predict using prompt model (happy path)."""
    mock_prompt_engine = MagicMock()
    mock_prompt_engine.is_loaded = True
    mock_prompt_engine.predict.return_value = {
        "predicted_intent": "greeting",
        "confidence": 0.95,
        "latency_ms": 1500.0,
        "prompt_tokens": 512,
        "completion_tokens": 12
    }
    
    with patch("backend.api.predict.get_prompt_engine", return_value=mock_prompt_engine), \
         patch("backend.api.predict.Prediction") as mock_prediction_model, \
         patch("backend.api.predict.AsyncSession.add") as mock_db_add, \
         patch("backend.api.predict.AsyncSession.commit", new_callable=AsyncMock) as mock_db_commit:
        
        response = client.post(
            "/predict",
            json={"sentence": "hello there!", "model": "prompt"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["predicted_intent"] == "greeting"
        assert data["confidence"] == 0.95
        assert data["latency_ms"] == 1500.0
        assert data["prompt_tokens"] == 512
        assert data["completion_tokens"] == 12

def test_predict_finetuned_happy_path(client):
    """Test POST /predict using finetuned model (happy path)."""
    mock_finetuned_engine = MagicMock()
    mock_finetuned_engine.is_loaded = True
    mock_finetuned_engine.predict.return_value = {
        "predicted_intent": "pay_bill",
        "confidence": 0.88,
        "latency_ms": 45.5
    }
    mock_finetuned_engine.tokenizer.encode.return_value = [101, 102, 103]
    
    with patch("backend.api.predict.get_inference_engine", return_value=mock_finetuned_engine), \
         patch("backend.api.predict.Prediction") as mock_prediction_model, \
         patch("backend.api.predict.AsyncSession.add") as mock_db_add, \
         patch("backend.api.predict.AsyncSession.commit", new_callable=AsyncMock) as mock_db_commit:
         
        response = client.post(
            "/predict",
            json={"sentence": "pay my credit card bill", "model": "finetuned"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["predicted_intent"] == "pay_bill"
        assert data["confidence"] == 0.88
        assert data["latency_ms"] == 45.5
        assert data["prompt_tokens"] == 3
        assert data["completion_tokens"] == 0

def test_predict_invalid_model(client):
    """Test POST /predict with an unsupported model type."""
    response = client.post(
        "/predict",
        json={"sentence": "hello", "model": "non_existent_model"}
    )
    assert response.status_code == 400
    data = response.json()
    assert "error" in data
    assert "not supported" in data["error"]

def test_predict_malformed_input(client):
    """Test POST /predict with missing input sentence."""
    response = client.post(
        "/predict",
        json={"model": "prompt"}
    )
    assert response.status_code == 422
    data = response.json()
    assert "error" in data
    assert "detail" in data

def test_compare_happy_path(client):
    """Test POST /compare side-by-side results validation."""
    mock_prompt_engine = MagicMock()
    mock_prompt_engine.is_loaded = True
    mock_prompt_engine.predict.return_value = {
        "predicted_intent": "greeting",
        "confidence": 0.90,
        "latency_ms": 1200.0,
        "prompt_tokens": 512,
        "completion_tokens": 12
    }
    
    mock_finetuned_engine = MagicMock()
    mock_finetuned_engine.is_loaded = True
    mock_finetuned_engine.predict.return_value = {
        "predicted_intent": "greeting",
        "confidence": 0.95,
        "latency_ms": 35.0
    }
    mock_finetuned_engine.tokenizer.encode.return_value = [1, 2, 3]

    with patch("backend.api.predict.get_prompt_engine", return_value=mock_prompt_engine), \
         patch("backend.api.predict.get_inference_engine", return_value=mock_finetuned_engine), \
         patch("backend.api.predict.Prediction") as mock_prediction_model, \
         patch("backend.api.predict.AsyncSession.add") as mock_db_add, \
         patch("backend.api.predict.AsyncSession.commit", new_callable=AsyncMock) as mock_db_commit:

        response = client.post("/compare", json={"sentence": "hi there!"})
        assert response.status_code == 200
        data = response.json()
        assert data["sentence"] == "hi there!"
        assert data["prompt"]["predicted_intent"] == "greeting"
        assert data["finetuned"]["predicted_intent"] == "greeting"
        assert data["match"] is True
