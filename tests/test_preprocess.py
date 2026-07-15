import json
import shutil
import pytest
from pathlib import Path
from backend.utils.config import settings

def test_text_normalization():
    """Verify cleaning and normalisation logic in preprocessing."""
    from backend.ml.preprocess import clean_text
    
    # Check lowercase & whitespace normalization
    assert clean_text("  Hello   World!  ") == "hello world!"
    assert clean_text("CHECK   BALANCE  ") == "check balance"

def test_preprocessing_pipeline_idempotency(tmp_path):
    """Test preprocessing execution and idempotency check using temporary paths."""
    from backend.ml.preprocess import run_preprocessing
    
    # Override paths to temporary path to isolate test
    original_processed_dir = settings.PROCESSED_DATA_DIR
    temp_processed_dir = tmp_path / "processed"
    settings.PROCESSED_DATA_DIR = temp_processed_dir

    try:
        # Run preprocessing first time (takes dataset from raw)
        # To avoid huggingface hub call or long dataset preprocessing, we can check if label2id.json is generated
        # Let's run a mocked dataset pipeline or run the real preprocessing.
        # Since running preprocessing takes < 2 seconds because we load a local JSON archive/data/data_oos_plus.json,
        # we can run it completely!
        
        # Verify first run execution
        run_preprocessing()
        assert temp_processed_dir.exists()
        assert (temp_processed_dir / "label2id.json").exists()
        assert (temp_processed_dir / "train").exists()
        
        # Measure time for 2nd run to verify idempotency (should return immediately)
        t0 = time_time = pytest.importorskip("time").time()
        run_preprocessing()
        duration = pytest.importorskip("time").time() - t0
        
        # Second run should be almost instant (under 0.1 seconds)
        assert duration < 0.2
        
    finally:
        # Restore settings
        settings.PROCESSED_DATA_DIR = original_processed_dir
        if temp_processed_dir.exists():
            shutil.rmtree(temp_processed_dir)
