

import logging
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI

from backend.app.core.config import get_settings
from backend.app.core.logging_config import configure_logging


settings = get_settings()

configure_logging(debug=settings.debug)

logger = logging.getLogger("industrial_ai")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown."""

    logger.info(
        "Application startup",
        extra={"environment": settings.app_env},
    )

    yield

    logger.info("Application shutdown")


app = FastAPI(
    title=settings.app_name,
    description=(
        "An experimental platform for bearing predictive maintenance "
        "and fault investigation."
    ),
    version="0.1.0",
    debug=settings.debug,
    lifespan=lifespan,
)


@app.get("/health", tags=["System"])
async def health_check() -> dict[str, str]:
    """Return the current API health status."""

    logger.debug("Health check endpoint called")

    return {
        "status": "healthy",
        "application": settings.app_name,
    }
