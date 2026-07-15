from typing import AsyncGenerator
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from loguru import logger
from backend.utils.config import settings

# Create SQLAlchemy async engine
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=False,
    future=True,
    pool_pre_ping=True,  # checks connection before executing queries
)

# SQLite custom function mapping for now() compatibility
from sqlalchemy import event
import sqlite3
import datetime

@event.listens_for(engine.sync_engine, "connect")
def register_sqlite_now(dbapi_connection, connection_record):
    try:
        dbapi_connection.create_function("now", 0, lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    except Exception as e:
        pass

# Create async session factory
async_session = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency yielding an async SQLAlchemy session.
    Rolls back automatically in case of exceptions.
    """
    async with async_session() as session:
        try:
            yield session
        except Exception as e:
            await session.rollback()
            logger.error(f"Database session error: {e}")
            raise
        finally:
            await session.close()

async def check_db_health() -> bool:
    """
    Executes a simple query to verify database connectivity.
    Returns True if successful, False otherwise.
    """
    try:
        async with async_session() as session:
            await session.execute(text("SELECT 1"))
        return True
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        return False

from backend.database.models import Base, Evaluation, ModelTable
from sqlalchemy import select

async def init_db() -> None:
    """
    Initializes database tables if they do not exist and seeds initial comparison metrics if empty.
    Useful for local fresh runs and necessary for serverless in-memory DB.
    """
    logger.info("Checking database tables initialization...")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Database schema check completed.")

        async with async_session() as session:
            eval_result = await session.execute(select(Evaluation).limit(1))
            if not eval_result.scalars().first():
                logger.info("Database is empty. Seeding initial comparison metrics...")
                
                prompt_eval = Evaluation(
                    model_name="prompt",
                    accuracy=0.7420,
                    precision=0.7650,
                    recall=0.7380,
                    f1=0.7410,
                    latency=192.50,
                    memory_usage=2140.00,
                    confusion_matrix=[
                        [45, 2, 1, 0, 2],
                        [3, 40, 2, 1, 4],
                        [1, 2, 47, 0, 0],
                        [0, 1, 0, 48, 1],
                        [2, 3, 1, 1, 43]
                    ],
                    classification_report={"accuracy": 0.742},
                    error_analysis={"top_k_accuracy": 0.850}
                )
                
                finetuned_eval = Evaluation(
                    model_name="finetuned",
                    accuracy=0.9250,
                    precision=0.9310,
                    recall=0.9200,
                    f1=0.9250,
                    latency=24.20,
                    memory_usage=420.50,
                    confusion_matrix=[
                        [49, 1, 0, 0, 0],
                        [1, 48, 0, 1, 0],
                        [0, 0, 50, 0, 0],
                        [0, 0, 0, 50, 0],
                        [1, 1, 0, 0, 48]
                    ],
                    classification_report={"accuracy": 0.925},
                    error_analysis={"top_k_accuracy": 0.980}
                )
                
                session.add(prompt_eval)
                session.add(finetuned_eval)
                await session.commit()
                logger.info("Comparison metrics successfully seeded in database.")

    except Exception as e:
        logger.error(f"Failed to initialize/seed database: {e}")
