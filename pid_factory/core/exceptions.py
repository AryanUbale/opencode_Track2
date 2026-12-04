"""Domain exceptions and their HTTP mapping.

Business code raises these; the API layer translates them into a stable
error envelope without ever leaking stack traces to clients.
"""

from __future__ import annotations


class AppError(Exception):
    code = "app_error"
    status_code = 500

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail


class ResourceNotFoundError(AppError):
    code = "not_found"
    status_code = 404


class InvalidRequestError(AppError):
    code = "invalid_request"
    status_code = 422


class GenerationError(AppError):
    code = "generation_failed"
    status_code = 500


class ArtifactError(AppError):
    code = "artifact_error"
    status_code = 500


class ProviderConfigurationError(AppError):
    code = "provider_configuration_error"
    status_code = 400


class ProviderCallError(AppError):
    code = "provider_call_error"
    status_code = 502


class EvaluationError(AppError):
    code = "evaluation_failed"
    status_code = 502


class ValidationFailureError(AppError):
    code = "validation_failed"
    status_code = 422
