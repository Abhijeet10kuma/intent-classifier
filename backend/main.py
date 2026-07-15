from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from backend.utils.logger import setup_logging
from backend.database.connection import check_db_health
from backend.api.models import HealthResponse
from backend.api import predict, train, evaluate
from backend.services.prompt_engine import init_prompt_model, get_prompt_engine

# Initialize structured JSON logging
setup_logging()

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting IntentClassifier Pro Backend API...")
    # Initialize database tables and seed metrics if empty
    try:
        from backend.database.connection import init_db
        await init_db()
    except Exception as e:
        logger.error(f"Failed to initialize database during lifespan startup: {e}")
        
    # Pre-load/warmup prompt model once at process startup
    try:
        init_prompt_model()
    except Exception as e:
        logger.error(f"Failed to load prompt model at process startup: {e}")
    yield
    logger.info("Shutting down IntentClassifier Pro Backend API...")

app = FastAPI(
    title="IntentClassifier Pro API",
    description="Backend API for Intent Classification models comparison",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Standardized global error response handlers
from fastapi import Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": str(exc.detail), "detail": str(exc.detail)}
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": "Validation Error", "detail": str(exc.errors())}
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled server error: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal Server Error", "detail": str(exc)}
    )

# Include API routers
app.include_router(predict.router)
app.include_router(train.router)
app.include_router(evaluate.router)

# Mount static files and serve frontend dashboard
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app.mount("/static", StaticFiles(directory="backend/static"), name="static")

@app.get("/", tags=["UI"])
async def serve_dashboard():
    """Serves the dashboard single-page application."""
    return FileResponse("backend/static/index.html")

@app.get("/nexus", tags=["UI"])
async def serve_nexus():
    """Serves the cinematic NEXUS 3D Solving Cube Hero landing page."""
    return FileResponse("nexus/index.html")

@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    """
    Perform health check verification.
    Verifies connection to the PostgreSQL database and reports model status.
    """
    is_db_connected = await check_db_health()
    status = "healthy" if is_db_connected else "unhealthy"
    db_status = "connected" if is_db_connected else "disconnected"
    
    # Dynamically check model loaded status
    try:
        engine = get_prompt_engine()
        models_loaded = engine.is_loaded
    except Exception:
        models_loaded = False
    
    logger.info(f"Health check invoked. API Status: {status}, Database: {db_status}, Models Loaded: {models_loaded}")
    
    return HealthResponse(
        status=status,
        database=db_status,
        models_loaded=models_loaded
    )
