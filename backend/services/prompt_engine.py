from backend.ml.prompt_model import PromptModelWrapper
from loguru import logger

# Module-level singleton instance
_prompt_model_instance = None

def get_prompt_engine() -> PromptModelWrapper:
    """
    Returns the singleton instance of the PromptModelWrapper.
    """
    global _prompt_model_instance
    if _prompt_model_instance is None:
        _prompt_model_instance = PromptModelWrapper()
    return _prompt_model_instance

def init_prompt_model() -> None:
    """
    Triggers loading of model weights. Call this during application lifespan startup
    to avoid per-request load latency.
    """
    engine = get_prompt_engine()
    if not engine.is_loaded:
        logger.info("Initializing prompting model singleton...")
        engine.load_model()
