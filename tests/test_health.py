import pytest
from unittest.mock import patch, AsyncMock

def test_health_endpoint_success(client):
    """Test /health when database connection is healthy."""
    with patch("backend.main.check_db_health", new_callable=AsyncMock) as mock_health:
        mock_health.return_value = True
        
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["database"] == "connected"
        assert "models_loaded" in data

def test_health_endpoint_failure(client):
    """Test /health when database connection fails."""
    with patch("backend.main.check_db_health", new_callable=AsyncMock) as mock_health:
        mock_health.return_value = False
        
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "unhealthy"
        assert data["database"] == "disconnected"
