import pytest
from pathlib import Path
from unittest.mock import patch, AsyncMock
from backend.utils.config import settings

def test_lora_training_smoke_test(tmp_path):
    """
    Executes a real 1-step LoRA training pipeline on a tiny subset.
    Verifies that the training successfully executes on CPU and writes checkpoints to disk.
    """
    # 1. Override training parameters for test speed
    original_epochs = settings.training.epochs
    original_batch_size = settings.training.batch_size
    
    settings.training.epochs = 0.001  # Leads to 1-2 steps
    settings.training.batch_size = 2
    
    # 2. Mock database write so Postgres connectivity isn't required in unit test environment
    with patch("backend.ml.lora_train.save_results_to_db", new_callable=AsyncMock) as mock_db_save:
        from backend.ml.lora_train import run_lora_training
        
        try:
            best_checkpoint_path = run_lora_training()
            checkpoint_dir = Path(best_checkpoint_path)
            
            # 3. Assert adapter files are correctly saved to checkpoints
            assert checkpoint_dir.exists()
            assert (checkpoint_dir / "adapter_config.json").exists()
            assert (checkpoint_dir / "adapter_model.safetensors").exists()
            assert (checkpoint_dir / "label2id.json").exists()
            
            # Assert mock save function was called
            assert mock_db_save.called
            
        finally:
            # Restore configs
            settings.training.epochs = original_epochs
            settings.training.batch_size = original_batch_size
            
            # Clean up checkpoints folder after test runs
            # We can keep it or delete it. Since it was saved in checkpoints/best_lora, we can keep it as the dev model.
