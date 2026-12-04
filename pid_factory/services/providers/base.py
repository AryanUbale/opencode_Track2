"""Provider protocol shared by real VLM clients and the offline simulator."""

from __future__ import annotations

from dataclasses import dataclass

from pid_factory.core.logging import sanitize_text
from pid_factory.schemas.evaluation import EvaluationMode, ProviderName
from pid_factory.schemas.task import TaskRecord


@dataclass(frozen=True)
class ProviderRequest:
    prompt: str
    model: str
    api_key: str | None
    image_png: bytes | None
    mode: EvaluationMode
    task: TaskRecord | None = None


@dataclass(frozen=True)
class ProviderResponse:
    text: str
    latency_ms: float
    simulated: bool = False


class ProviderError(Exception):
    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = sanitize_text(message, limit=320)
        self.retryable = retryable


class VLMProvider:
    name: ProviderName = ProviderName.OFFLINE
    default_model: str = "unknown"
    requires_key: bool = False
    description: str = ""

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        raise NotImplementedError


def classify_exception(exc: Exception) -> ProviderError:
    """Convert an SDK exception into a safe domain error + retry decision."""
    text = sanitize_text(str(exc) or exc.__class__.__name__, limit=300)
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    lowered = text.lower()
    auth_like = any(
        marker in lowered
        for marker in ("invalid api key", "api key not valid", "unauthorized", "forbidden")
    )
    retryable = True
    if auth_like or status in (400, 401, 403, 404) or isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
        retryable = False
    return ProviderError(
        f"{exc.__class__.__name__}: {text}",
        retryable=retryable,
    )
