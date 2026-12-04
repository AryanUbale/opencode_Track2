"""Google Gemini adapter using the official google-genai async client."""

from __future__ import annotations

import time

from pid_factory.schemas.evaluation import EvaluationMode, ProviderName
from pid_factory.services.providers.base import (
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    VLMProvider,
    classify_exception,
)


class GeminiProvider(VLMProvider):
    name = ProviderName.GEMINI
    requires_key = True

    def __init__(self, default_model: str) -> None:
        self.default_model = default_model
        self.description = "Google Gemini multimodal models via google-genai."

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        if not request.api_key:
            raise ProviderError("missing API key for provider", retryable=False)
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover
            raise ProviderError("google-genai SDK is not installed", retryable=False) from exc

        started = time.perf_counter()
        try:
            client = genai.Client(api_key=request.api_key)
            contents: list | str
            if request.mode is EvaluationMode.VISION:
                if not request.image_png:
                    raise ProviderError(
                        "vision request is missing image bytes", retryable=False
                    )
                contents = [
                    types.Part.from_bytes(data=request.image_png, mime_type="image/png"),
                    request.prompt,
                ]
            else:
                contents = request.prompt
            response = await client.aio.models.generate_content(
                model=request.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=900,
                ),
            )
            text = getattr(response, "text", None)
            if not text:
                candidates = getattr(response, "candidates", None) or []
                parts = []
                for candidate in candidates:
                    content = getattr(candidate, "content", None)
                    for part in getattr(content, "parts", []) if content else []:
                        if getattr(part, "text", None):
                            parts.append(part.text)
                text = "\n".join(parts)
            if not text:
                raise ProviderError("provider returned an empty response", retryable=True)
            latency_ms = (time.perf_counter() - started) * 1000.0
            return ProviderResponse(text=str(text), latency_ms=round(latency_ms, 2))
        except ProviderError:
            raise
        except Exception as exc:
            raise classify_exception(exc) from exc
