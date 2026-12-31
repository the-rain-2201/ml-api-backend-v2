from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.api.v1.routes import router as v1_router
from app.services.model_service import model_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load the model once
    model_service.load()
    yield
    # Shutdown: nothing to clean up yet


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

app.include_router(v1_router, prefix="/api/v1")