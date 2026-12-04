"""Dependency injection for API handlers (no business logic here)."""

from __future__ import annotations

from fastapi import Request

from pid_factory.core.config import Settings
from pid_factory.services.evaluator_service import EvaluatorService
from pid_factory.services.generator_service import GeneratorService
from pid_factory.services.repository import TaskRepository
from pid_factory.services.validator_service import ValidatorService


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_repository(request: Request) -> TaskRepository:
    return request.app.state.repository


def get_generator(request: Request) -> GeneratorService:
    return request.app.state.generator


def get_validator(request: Request) -> ValidatorService:
    return request.app.state.validator


def get_evaluator(request: Request) -> EvaluatorService:
    return request.app.state.evaluator
