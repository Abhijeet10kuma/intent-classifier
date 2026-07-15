import os
import sys
import pytest
import asyncio
import nest_asyncio
from pathlib import Path
from fastapi.testclient import TestClient

# Ensure nest_asyncio is applied for async database testing in pytest loop
nest_asyncio.apply()

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Force dev.db SQLite URL for all test DB transactions
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///d:/INTENTCLASSIFIER/data/dev.db"
os.environ["SECRET_KEY"] = "testsecretkeyforhardening"
os.environ["MODEL_PATH"] = "checkpoints/"

# Mock the prompting model loading to avoid downloading/loading Qwen in tests
from unittest.mock import MagicMock
import backend.services.prompt_engine
backend.services.prompt_engine.init_prompt_model = MagicMock()

from backend.main import app
from backend.database.connection import engine

@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for each test session."""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    yield loop
    loop.close()

@pytest.fixture(scope="session")
def client():
    """Provides a TestClient for testing API endpoints."""
    with TestClient(app) as test_client:
        yield test_client
