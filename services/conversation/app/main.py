"""FastAPI application entry point for the Section B conversation backend."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import control_client as control_client_module
from app.api.websocket import router as websocket_router


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Manage shared client lifecycles across application startup and shutdown."""
    try:
        yield
    finally:
        await control_client_module.control_client.aclose()


app = FastAPI(
    title="Multilingual Banking Conversation Backend",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(websocket_router)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Report that the backend process is running."""
    return {"status": "ok"}
