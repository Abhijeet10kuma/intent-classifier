import logging
import sys
from loguru import logger

class InterceptHandler(logging.Handler):
    """
    Intercept standard library logging messages and route them to loguru.
    """
    def emit(self, record: logging.LogRecord) -> None:
        # Get corresponding Loguru level if it exists
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Find caller from where originated the logged message
        frame, depth = logging.currentframe(), 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())

def setup_logging() -> None:
    try:
        # Ensure stdout handles unicode characters on Windows (like emoji icons in serialize=True)
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

        # Remove default loguru handler
        logger.remove()
        
        # Add custom handler to output structured JSON to stdout
        logger.add(
            sys.stdout,
            serialize=True,
            level="INFO",
            colorize=False
        )
        
        # Intercept root logging
        logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
        
        # Route specific library loggers to loguru
        for name in ["uvicorn", "uvicorn.error", "uvicorn.access", "sqlalchemy", "alembic"]:
            _logger = logging.getLogger(name)
            _logger.handlers = [InterceptHandler()]
            _logger.propagate = False
    except Exception as e:
        import sys
        print(f"Warning: Failed to setup custom structured logging: {e}", file=sys.stderr)
