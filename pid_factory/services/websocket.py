"""WebSocket support for real-time updates in the Web Studio."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel

logger = logging.getLogger(__name__)


# ============================================================
# Message Types
# ============================================================

class WSMessage(BaseModel):
    type: str
    payload: dict[str, Any] = {}
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    request_id: str | None = None


class WSProgress(BaseModel):
    task_id: str
    progress: float  # 0.0 - 1.0
    message: str
    stage: str  # "generating", "validating", "evaluating", "rendering"


class WSEvent(BaseModel):
    event: str
    data: dict


# ============================================================
# Connection Manager
# ============================================================

@dataclass
class Connection:
    websocket: Any  # WebSocket
    client_id: str
    connected_at: datetime
    subscriptions: set[str] = field(default_factory=set)
    metadata: dict = field(default_factory=dict)


class ConnectionManager:
    """Manages WebSocket connections and message broadcasting."""

    def __init__(self) -> None:
        self._connections: dict[str, Connection] = {}
        self._topic_subscribers: defaultdict[str, set[str]] = defaultdict(set)
        self._lock = asyncio.Lock()

    async def connect(self, websocket: Any, client_id: str) -> Connection:
        await websocket.accept()
        conn = Connection(
            websocket=websocket,
            client_id=client_id,
            connected_at=datetime.now(UTC),
        )
        async with self._lock:
            self._connections[client_id] = conn
        logger.info("Client connected: %s (total: %d)", client_id, len(self._connections))
        return conn

    async def disconnect(self, client_id: str) -> None:
        async with self._lock:
            conn = self._connections.pop(client_id, None)
            if conn:
                for topic in conn.subscriptions:
                    self._topic_subscribers[topic].discard(client_id)
        logger.info("Client disconnected: %s (total: %d)", client_id, len(self._connections))

    async def subscribe(self, client_id: str, topic: str) -> bool:
        async with self._lock:
            conn = self._connections.get(client_id)
            if not conn:
                return False
            conn.subscriptions.add(topic)
            self._topic_subscribers[topic].add(client_id)
            return True

    async def unsubscribe(self, client_id: str, topic: str) -> bool:
        async with self._lock:
            conn = self._connections.get(client_id)
            if not conn:
                return False
            conn.subscriptions.discard(topic)
            self._topic_subscribers[topic].discard(client_id)
            return True

    async def send_personal(self, client_id: str, message: WSMessage) -> bool:
        async with self._lock:
            conn = self._connections.get(client_id)
            if not conn:
                return False
        try:
            await conn.websocket.send_text(message.model_dump_json())
            return True
        except Exception as e:
            logger.error("Failed to send to %s: %s", client_id, e)
            await self.disconnect(client_id)
            return False

    async def broadcast(self, topic: str, message: WSMessage) -> int:
        """Broadcast to all subscribers of a topic."""
        async with self._lock:
            subscribers = self._topic_subscribers.get(topic, set()).copy()

        sent = 0
        for client_id in subscribers:
            if await self.send_personal(client_id, message):
                sent += 1
        return sent

    async def broadcast_progress(self, topic: str, progress: WSProgress) -> int:
        return await self.broadcast(topic, WSMessage(type="progress", payload=progress.model_dump()))

    async def broadcast_event(self, topic: str, event: str, data: dict) -> int:
        return await self.broadcast(topic, WSMessage(type="event", payload={"event": event, "data": data}))

    def get_connection_count(self) -> int:
        return len(self._connections)

    def get_topic_subscribers(self, topic: str) -> int:
        return len(self._topic_subscribers.get(topic, set()))


# ============================================================
# Global Manager
# ============================================================

_manager: ConnectionManager | None = None


def get_ws_manager() -> ConnectionManager:
    global _manager
    if _manager is None:
        _manager = ConnectionManager()
    return _manager


# ============================================================
# FastAPI WebSocket Endpoint Helper
# ============================================================

async def ws_endpoint(
    websocket: WebSocket,
    client_id: str,
    manager: ConnectionManager | None = None,
) -> None:
    """Standard WebSocket endpoint handler."""
    mgr = manager or get_ws_manager()
    conn = await mgr.connect(websocket, client_id)
    try:
        # Send welcome message
        await mgr.send_personal(
            client_id,
            WSMessage(type="welcome", payload={"client_id": client_id, "message": "Connected to P&ID Studio"}),
        )

        while True:
            try:
                data = await websocket.receive_text()
                msg = json.loads(data)
                await handle_ws_message(mgr, conn, msg)
            except WebSocketDisconnect:
                break
            except json.JSONDecodeError:
                await mgr.send_personal(
                    client_id,
                    WSMessage(type="error", payload={"message": "Invalid JSON"}),
                )
            except Exception as e:
                logger.error("WS error for %s: %s", client_id, e)
                await mgr.send_personal(
                    client_id,
                    WSMessage(type="error", payload={"message": str(e)}),
                )
    finally:
        await mgr.disconnect(client_id)


async def handle_ws_message(manager: ConnectionManager, conn: Connection, msg: dict) -> None:
    """Handle incoming WebSocket message."""
    action = msg.get("action")
    payload = msg.get("payload", {})
    request_id = msg.get("request_id")

    if action == "subscribe":
        topic = payload.get("topic")
        if topic:
            await manager.subscribe(conn.client_id, topic)
            await manager.send_personal(
                conn.client_id,
                WSMessage(type="subscribed", payload={"topic": topic}, request_id=request_id),
            )

    elif action == "unsubscribe":
        topic = payload.get("topic")
        if topic:
            await manager.unsubscribe(conn.client_id, topic)
            await manager.send_personal(
                conn.client_id,
                WSMessage(type="unsubscribed", payload={"topic": topic}, request_id=request_id),
            )

    elif action == "ping":
        await manager.send_personal(
            conn.client_id,
            WSMessage(type="pong", payload={"timestamp": datetime.now(UTC).isoformat()}, request_id=request_id),
        )

    elif action == "get_status":
        await manager.send_personal(
            conn.client_id,
            WSMessage(
                type="status",
                payload={
                    "connections": manager.get_connection_count(),
                    "subscriptions": list(conn.subscriptions),
                },
                request_id=request_id,
            ),
        )

    else:
        await manager.send_personal(
            conn.client_id,
            WSMessage(type="error", payload={"message": f"Unknown action: {action}"}, request_id=request_id),
        )


# ============================================================
# Topic Constants
# ============================================================

class Topics:
    GENERATION = "generation"
    VALIDATION = "validation"
    EVALUATION = "evaluation"
    GENERAL = "general"
    SYSTEM = "system"


# ============================================================
# Convenience Functions for Services
# ============================================================

async def notify_generation_start(batch_id: str, worlds: int, manager: ConnectionManager | None = None) -> int:
    mgr = manager or get_ws_manager()
    return await mgr.broadcast_event(
        Topics.GENERATION,
        "started",
        {"batch_id": batch_id, "worlds": worlds, "timestamp": datetime.now(UTC).isoformat()},
    )


async def notify_generation_progress(batch_id: str, world_index: int, message: str, manager: ConnectionManager | None = None) -> int:
    mgr = manager or get_ws_manager()
    progress = WSProgress(
        task_id=batch_id,
        progress=world_index / 100,  # rough estimate
        message=message,
        stage="generating",
    )
    return await mgr.broadcast_progress(Topics.GENERATION, progress)


async def notify_generation_complete(batch_id: str, task_count: int, manager: ConnectionManager | None = None) -> int:
    mgr = manager or get_ws_manager()
    return await mgr.broadcast_event(
        Topics.GENERATION,
        "completed",
        {"batch_id": batch_id, "task_count": task_count, "timestamp": datetime.now(UTC).isoformat()},
    )


async def notify_validation_start(task_id: str, manager: ConnectionManager | None = None) -> int:
    mgr = manager or get_ws_manager()
    return await mgr.broadcast_event(
        Topics.VALIDATION,
        "started",
        {"task_id": task_id, "timestamp": datetime.now(UTC).isoformat()},
    )


async def notify_validation_complete(task_id: str, verdict: str, manager: ConnectionManager | None = None) -> int:
    mgr = manager or get_ws_manager()
    return await mgr.broadcast_event(
        Topics.VALIDATION,
        "completed",
        {"task_id": task_id, "verdict": verdict, "timestamp": datetime.now(UTC).isoformat()},
    )


async def notify_evaluation_start(batch_id: str, task_count: int, provider: str, mode: str, manager: ConnectionManager | None = None) -> int:
    mgr = manager or get_ws_manager()
    return await mgr.broadcast_event(
        Topics.EVALUATION,
        "started",
        {
            "batch_id": batch_id,
            "task_count": task_count,
            "provider": provider,
            "mode": mode,
            "timestamp": datetime.now(UTC).isoformat(),
        },
    )


async def notify_evaluation_progress(batch_id: str, completed: int, total: int, manager: ConnectionManager | None = None) -> int:
    mgr = manager or get_ws_manager()
    progress = WSProgress(
        task_id=batch_id,
        progress=completed / total if total > 0 else 0,
        message=f"Evaluated {completed}/{total} tasks",
        stage="evaluating",
    )
    return await mgr.broadcast_progress(Topics.EVALUATION, progress)


async def notify_evaluation_complete(batch_id: str, accuracy: float, manager: ConnectionManager | None = None) -> int:
    mgr = manager or get_ws_manager()
    return await mgr.broadcast_event(
        Topics.EVALUATION,
        "completed",
        {"batch_id": batch_id, "accuracy": accuracy, "timestamp": datetime.now(UTC).isoformat()},
    )