import os
from pathlib import Path
from typing import List
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from loguru import logger

# Base directory of the project (backend/)
BASE_DIR = Path(__file__).resolve().parent.parent

class ModelConfig(BaseModel):
    name: str = "IntentClassifier Pro"
    version: str = "1.0.0"
    type: str = "prompted_llm"
    checkpoint_path: str = "checkpoints/default"
    base_lora_model: str = "distilbert-base-uncased"
    prompt_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"

class TrainingConfig(BaseModel):
    learning_rate: float = 0.0001
    batch_size: int = 32
    epochs: int = 5
    lora_rank: int = 8
    lora_alpha: int = 16
    dropout: float = 0.1
    optimizer: str = "adamw"
    scheduler: str = "linear"
    gradient_accumulation_steps: int = 1
    patience: int = 3
    wandb_enabled: bool = False

class Settings(BaseSettings):
    # Secrets loaded from environment/.env
    API_KEYS: str = ""
    DATABASE_URL: str = "sqlite+aiosqlite:///d:/INTENTCLASSIFIER/data/dev.db"
    MODEL_PATH: str = "checkpoints/"
    SECRET_KEY: str = "devsecretkeychangeinprod"

    # Directories (resolved relative to workspace root)
    DATA_DIR: Path = BASE_DIR.parent / "data"
    PROCESSED_DATA_DIR: Path = BASE_DIR.parent / "data" / "processed"


    # Nested configurations loaded from YAML
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @property
    def api_keys_list(self) -> List[str]:
        if not self.API_KEYS:
            return []
        return [k.strip() for k in self.API_KEYS.split(",") if k.strip()]

def load_settings() -> Settings:
    # 1. Load model config YAML
    model_yaml_path = BASE_DIR / "configs" / "model.yaml"
    model_data = {}
    if model_yaml_path.exists():
        with open(model_yaml_path, "r", encoding="utf-8") as f:
            yaml_content = yaml.safe_load(f)
            if yaml_content and "model" in yaml_content:
                model_data = yaml_content["model"]

    # 2. Load training config YAML
    training_yaml_path = BASE_DIR / "configs" / "training.yaml"
    training_data = {}
    if training_yaml_path.exists():
        with open(training_yaml_path, "r", encoding="utf-8") as f:
            yaml_content = yaml.safe_load(f)
            if yaml_content and "training" in yaml_content:
                training_data = yaml_content["training"]

    # 3. Instantiate settings
    s = Settings(
        model=ModelConfig(**model_data) if model_data else ModelConfig(),
        training=TrainingConfig(**training_data) if training_data else TrainingConfig()
    )
    # Check if running in Vercel environment
    if os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"):
        s.DATABASE_URL = "sqlite+aiosqlite:///:memory:"
        logger.info("Vercel environment detected. Overriding DATABASE_URL to in-memory SQLite.")
    return s

# Singleton settings instance
settings = load_settings()
