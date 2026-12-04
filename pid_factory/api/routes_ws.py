"""WebSocket routes for real-time updates."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, WebSocket
from fastapi.security import APIKeyQuery

from pid_factory.api.deps import get_app_settings
from pid_factory.core.config import Settings
from pid_factory.services.websocket import (
    ConnectionManager,
    get_ws_manager,
    ws_endpoint,
)

router = APIRouter(prefix="/api/ws", tags=["websocket"])

# API key for WebSocket authentication (optional)
ws_api_key = APIKeyQuery(name="api_key", auto_error=False)


@router.websocket("/connect")
async def websocket_connect(
    websocket: WebSocket,
    client_id: str = Query(..., min_length=1, max_length=64),
    api_key: str | None = Depends(ws_api_key),
    settings: Settings = Depends(get_app_settings),
):
    """WebSocket endpoint for real-time updates.

    Connect with: ws://host/api/ws/connect?client_id=my-client-123
    """
    # Optional: verify API key if provided
    if api_key and settings.gemini_api_key and api_key != settings.gemini_api_key.get_secret_value():
        await websocket.close(code=4001, reason="Invalid API key")
        return

    manager = get_ws_manager()
    await ws_endpoint(websocket, client_id, manager)


@router.get("/stats")
async def websocket_stats(
    manager: ConnectionManager = Depends(lambda: get_ws_manager()),
):
    """Get WebSocket connection statistics."""
    return {
        "connections": manager.get_connection_count(),
        "topics": {
            topic: manager.get_topic_subscribers(topic)
            for topic in ["generation", "validation", "evaluation", "general", "system"]
        },
    }