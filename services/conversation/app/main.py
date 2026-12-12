"""FastAPI application entry point for the Section B conversation backend."""

from fastapi import FastAPI

from app.api.websocket import router as websocket_router

app = FastAPI(title="Multilingual Banking Conversation Backend", version="0.1.0")
app.include_router(websocket_router)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Report that the backend process is running."""
    return {"status": "ok"}
