"""Async multi-provider evaluation orchestrator.

The evaluator owns concurrency, retries, timeouts and result assembly. It uses
the symbolic grader for every judgement; providers only contribute text.
"""

from __future__ import annotations

import asyncio
import random
import secrets
import time
from datetime import UTC, datetime

from pid_factory.core.config import Settings
from pid_factory.core.exceptions import (
    ArtifactError,
    InvalidRequestError,
    ProviderConfigurationError,
    ResourceNotFoundError,
)
from pid_factory.core.logging import get_logger, sanitize_text
from pid_factory.schemas.evaluation import (
    EvalResult,
    EvaluateRequest,
    EvaluateResponse,
    EvaluationMode,
    ProviderInfo,
    ProviderListResponse,
)
from pid_factory.schemas.task import ProviderName, TaskRecord
from pid_factory.services.analytics import summarize_eval_results
from pid_factory.services.grading import build_prompt, grade_response
from pid_factory.services.providers import (
    GeminiProvider,
    OfflineSimulator,
    OpenAICompatibleProvider,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    VLMProvider,
)
from pid_factory.services.providers.base import classify_exception
from pid_factory.services.repository import TaskRepository

logger = get_logger(__name__)


class EvaluatorService:
    def __init__(self, settings: Settings, repository: TaskRepository) -> None:
        self.settings = settings
        self.repository = repository
        self._providers: dict[ProviderName, VLMProvider] = {
            ProviderName.GEMINI: GeminiProvider(settings.gemini_model),
            ProviderName.OPENAI: OpenAICompatibleProvider(
                name=ProviderName.OPENAI,
                default_model=settings.openai_model,
                description="OpenAI multimodal models via the official SDK.",
            ),
            ProviderName.OPENROUTER: OpenAICompatibleProvider(
                name=ProviderName.OPENROUTER,
                default_model=settings.openrouter_model,
                base_url=settings.openrouter_base_url,
                description="Frontier models routed through OpenRouter.",
                referer=settings.openrouter_referer,
                title=settings.openrouter_title,
            ),
            ProviderName.OFFLINE: OfflineSimulator(settings.offline_latency_ms),
        }

    # ------------------------------------------------------------------
    def list_providers(self) -> ProviderListResponse:
        keys = self.settings.provider_keys()
        infos: list[ProviderInfo] = []
        labels = {
            ProviderName.GEMINI: "Google Gemini",
            ProviderName.OPENAI: "OpenAI",
            ProviderName.OPENROUTER: "OpenRouter",
            ProviderName.OFFLINE: "Offline Simulator",
        }
        for provider in ProviderName:
            implementation = self._providers[provider]
            configured = provider is ProviderName.OFFLINE or bool(keys.get(provider.value))
            infos.append(
                ProviderInfo(
                    provider=provider,
                    label=labels[provider],
                    available=configured,
                    requires_key=implementation.requires_key,
                    key_configured=bool(keys.get(provider.value)),
                    default_model=implementation.default_model,
                    description=implementation.description,
                )
            )
        return ProviderListResponse(providers=infos)

    # ------------------------------------------------------------------
    def model_for(self, request: EvaluateRequest) -> str:
        provider = self._providers[request.provider]
        if request.provider is ProviderName.OFFLINE:
            return provider.default_model
        return request.model or provider.default_model

    def _resolve_key(self, provider: ProviderName, header_key: str | None) -> str | None:
        provided = (header_key or "").strip() or None
        if provided:
            return provided
        return self.settings.provider_keys().get(provider.value)

    # ------------------------------------------------------------------
    async def evaluate(
        self,
        request: EvaluateRequest,
        *,
        provider_api_key: str | None = None,
    ) -> EvaluateResponse:
        if len(request.task_ids) > self.settings.max_eval_tasks:
            raise InvalidRequestError(
                f"task_ids exceeds server limit ({self.settings.max_eval_tasks})"
            )
        provider_impl = self._providers[request.provider]
        if provider_impl.requires_key:
            key = self._resolve_key(request.provider, provider_api_key)
            if not key:
                raise ProviderConfigurationError(
                    f"{request.provider.value} requires an API key; provide one in "
                    "the UI or configure it in the environment"
                )
        else:
            key = None

        tasks: list[TaskRecord] = []
        for task_id in request.task_ids:
            try:
                tasks.append(self.repository.get_task(task_id))
            except ResourceNotFoundError as exc:
                raise ResourceNotFoundError(f"task {task_id} was not found") from exc

        model = self.model_for(request)
        batch_id = f"eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(3)}"
        semaphore = asyncio.Semaphore(self.settings.vlm_concurrency)
        started = time.perf_counter()

        outcomes = await asyncio.gather(
            *[
                self._evaluate_one(
                    task=task,
                    provider=provider_impl,
                    provider_name=request.provider,
                    model=model,
                    mode=request.mode,
                    api_key=key,
                    batch_id=batch_id,
                    index=index,
                    semaphore=semaphore,
                )
                for index, task in enumerate(tasks, start=1)
            ]
        )
        results = [outcome[0] for outcome in outcomes]
        warnings: list[str] = []
        for _, warning in outcomes:
            if warning and warning not in warnings:
                warnings.append(warning)
        if request.provider is ProviderName.OFFLINE:
            warnings.append(
                "Offline Simulator results are heuristic and illustrative; they are "
                "not a real frontier-model benchmark."
            )

        summary = summarize_eval_results(results)
        response = EvaluateResponse(
            evaluation_batch_id=batch_id,
            provider=request.provider,
            model=model,
            mode=request.mode,
            summary=summary,
            results=results,
            warnings=warnings,
        )
        try:
            self.repository.save_evaluation(response)
        except ArtifactError:
            logger.exception("failed to persist evaluation batch %s", batch_id)
            warnings.append("Evaluation completed but the report could not be persisted.")
        logger.info(
            "evaluation complete",
            extra={
                "event": "evaluation_complete",
                "provider": request.provider.value,
                "mode": request.mode.value,
                "tasks": len(results),
                "duration_ms": round((time.perf_counter() - started) * 1000.0, 2),
            },
        )
        return response

    # ------------------------------------------------------------------
    async def _evaluate_one(
        self,
        *,
        task: TaskRecord,
        provider: VLMProvider,
        provider_name: ProviderName,
        model: str,
        mode: EvaluationMode,
        api_key: str | None,
        batch_id: str,
        index: int,
        semaphore: asyncio.Semaphore,
    ) -> tuple[EvalResult, str | None]:
        warning: str | None = None
        image_bytes: bytes | None = None
        if mode is EvaluationMode.VISION:
            try:
                image_bytes = self.repository.store.read_bytes(task.image_path)
            except ArtifactError as exc:
                warning = f"task {task.task_id}: image unavailable ({exc})"
                return (
                    self._error_result(
                        task=task,
                        provider_name=provider_name,
                        model=model,
                        mode=mode,
                        batch_id=batch_id,
                        index=index,
                        message="task image unavailable for vision mode",
                        latency_ms=0.0,
                    ),
                    warning,
                )

        prompt = build_prompt(task, mode)
        provider_request = ProviderRequest(
            prompt=prompt,
            model=model,
            api_key=api_key,
            image_png=image_bytes,
            mode=mode,
            task=task,
        )
        started = time.perf_counter()
        last_error: ProviderError | None = None
        response: ProviderResponse | None = None

        async with semaphore:
            for attempt in range(self.settings.vlm_max_retries + 1):
                try:
                    async with asyncio.timeout(self.settings.vlm_timeout_s):
                        response = await provider.generate(provider_request)
                    break
                except TimeoutError:
                    last_error = ProviderError(
                        f"request timed out after {self.settings.vlm_timeout_s:g}s",
                        retryable=True,
                    )
                except ProviderError as exc:
                    last_error = exc
                except Exception as exc:  # defensive: normalize unexpected SDK errors
                    last_error = classify_exception(exc)
                if (
                    last_error is None
                    or not last_error.retryable
                    or attempt >= self.settings.vlm_max_retries
                ):
                    break
                jitter = random.uniform(0.0, 0.25)
                await asyncio.sleep(min(0.8 * (2**attempt) + jitter, 6.0))

        latency_ms = (time.perf_counter() - started) * 1000.0
        if response is None:
            message = last_error.message if last_error else "provider failed"
            warning = f"{provider_name.value}: {sanitize_text(message, limit=180)}"
            return (
                self._error_result(
                    task=task,
                    provider_name=provider_name,
                    model=model,
                    mode=mode,
                    batch_id=batch_id,
                    index=index,
                    message=message,
                    latency_ms=round(latency_ms, 2),
                ),
                warning,
            )

        outcome = grade_response(task, response.text)
        result = EvalResult(
            eval_id=f"{batch_id}_{index:03d}",
            evaluation_batch_id=batch_id,
            task_id=task.task_id,
            task_type=task.task_type,
            difficulty=task.difficulty,
            provider=provider_name,
            model=model,
            mode=mode,
            status="ok",
            predicted_raw=response.text[:8000],
            extracted_answer=outcome.extracted.value,
            ground_truth_display=(
                outcome.expected.display if outcome.expected else task.ground_truth.display
            ),
            correct=outcome.correct,
            error_type=outcome.error_type,
            latency_ms=response.latency_ms or round(latency_ms, 2),
            simulated=response.simulated,
            created_at=datetime.now(UTC),
        )
        return result, warning

    @staticmethod
    def _error_result(
        *,
        task: TaskRecord,
        provider_name: ProviderName,
        model: str,
        mode: EvaluationMode,
        batch_id: str,
        index: int,
        message: str,
        latency_ms: float,
    ) -> EvalResult:
        return EvalResult(
            eval_id=f"{batch_id}_{index:03d}",
            evaluation_batch_id=batch_id,
            task_id=task.task_id,
            task_type=task.task_type,
            difficulty=task.difficulty,
            provider=provider_name,
            model=model,
            mode=mode,
            status="error",
            predicted_raw="",
            extracted_answer=None,
            ground_truth_display=task.ground_truth.display,
            correct=None,
            error_type="provider_or_timeout",
            error_message=sanitize_text(message, limit=320),
            latency_ms=latency_ms,
            simulated=False,
            created_at=datetime.now(UTC),
        )
