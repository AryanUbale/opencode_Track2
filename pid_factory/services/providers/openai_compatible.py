"""OpenAI-compatible chat adapter (OpenAI and OpenRouter)."""

from __future__ import annotations

import base64
import time

from pid_factory.schemas.evaluation import EvaluationMode, ProviderName
from pid_factory.services.providers.base import (
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    VLMProvider,
    classify_exception,
)


class OpenAICompatibleProvider(VLMProvider):
    requires_key = True

    def __init__(
        self,
        *,
        name: ProviderName,
        default_model: str,
        base_url: str | None = None,
        description: str = "",
        referer: str | None = None,
        title: str | None = None,
    ) -> None:
        self.name = name
        self.default_model = default_model
        self.base_url = base_url
        self.description = description
        self.referer = referer
        self.title = title

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        if not request.api_key:
            raise ProviderError("missing API key for provider", retryable=False)
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover - dependency is pinned
            raise ProviderError("openai SDK is not installed", retryable=False) from exc

        headers: dict[str, str] = {}
        if self.referer:
            headers["HTTP-Referer"] = self.referer
        if self.title:
            headers["X-Title"] = self.title

        started = time.perf_counter()
        client = AsyncOpenAI(
            api_key=request.api_key,
            base_url=self.base_url,
            timeout=60.0,
            max_retries=0,
            default_headers=headers or None,
        )
        content: list[dict] = [{"type": "text", "text": request.prompt}]
        if request.mode is EvaluationMode.VISION:
            if not request.image_png:
                raise ProviderError("vision request is missing image bytes", retryable=False)
            encoded = base64.b64encode(request.image_png).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                }
            )
        try:
            response = await client.chat.completions.create(
                model=request.model,
                messages=[{"role": "user", "content": content}],
                temperature=0.0,
                max_tokens=900,
            )
            message = response.choices[0].message.content if response.choices else None
            if isinstance(message, list):
                message = "".join(
                    str(part.get("text", "")) if isinstance(part, dict) else str(part)
                    for part in message
                )
            if not message:
                raise ProviderError("provider returned an empty response", retryable=True)
            latency_ms = (time.perf_counter() - started) * 1000.0
            return ProviderResponse(text=str(message), latency_ms=round(latency_ms, 2))
        except ProviderError:
            raise
        except Exception as exc:  # SDK / transport errors are normalized here.
            raise classify_exception(exc) from exc
