from fastapi import FastAPI

from app.core.config import settings
from app.api.v1.routes import router as v1_router

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
)

app.include_router(v1_router, prefix="/api/v1")