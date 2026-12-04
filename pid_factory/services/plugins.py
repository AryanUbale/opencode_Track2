"""Plugin system for extensible providers, tasks, validators, and hooks."""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


# ============================================================
# Plugin Base Classes
# ============================================================

class Plugin(ABC):
    """Base class for all plugins."""

    name: str
    version: str = "1.0.0"
    description: str = ""

    @abstractmethod
    def initialize(self, config: dict[str, Any]) -> None:
        """Called once when plugin is loaded."""

    @abstractmethod
    def shutdown(self) -> None:
        """Called when plugin is unloaded."""


class ProviderPlugin(Plugin):
    """Plugin that provides a VLM provider."""

    @abstractmethod
    def get_provider_name(self) -> str:
        """Return the provider identifier (e.g., 'my-custom-llm')."""

    @abstractmethod
    def get_provider_label(self) -> str:
        """Return human-readable label."""

    @abstractmethod
    def get_default_model(self) -> str:
        """Return default model identifier."""

    @abstractmethod
    def evaluate(
        self,
        tasks: list[Any],  # TaskRecord
        mode: str,  # "vision" | "blind"
        model: str | None,
        api_key: str | None,
    ) -> list[dict]:  # EvaluationResult
        """Evaluate tasks and return results."""


class TaskPlugin(Plugin):
    """Plugin that provides a custom task type."""

    @abstractmethod
    def get_task_type(self) -> str:
        """Return the task type identifier."""

    @abstractmethod
    def get_task_label(self) -> str:
        """Return human-readable label."""

    @abstractmethod
    def compile_task(
        self,
        world: Any,  # WorldState
        rng: Any,
    ) -> dict | None:
        """Compile a task from a world. Returns task dict or None if not applicable."""

    @abstractmethod
    def solve_task(self, task: Any) -> Any | None:  # GroundTruth
        """Solve the task symbolically."""


class ValidatorPlugin(Plugin):
    """Plugin that provides custom validation checks."""

    @abstractmethod
    def get_check_name(self) -> str:
        """Return the check identifier."""

    @abstractmethod
    def validate(self, task: Any, world: Any) -> tuple[bool, str]:
        """Return (passed, detail)."""


class HookPlugin(Plugin):
    """Plugin that provides lifecycle hooks."""

    def on_generation_start(self, request: Any) -> None:
        pass

    def on_generation_complete(self, result: Any) -> None:
        pass

    def on_task_created(self, task: Any) -> None:
        pass

    def on_validation_complete(self, report: Any) -> None:
        pass

    def on_evaluation_complete(self, result: Any) -> None:
        pass


# ============================================================
# Plugin Registry
# ============================================================

@dataclass
class PluginInfo:
    plugin: Plugin
    entry_point: str
    enabled: bool = True
    config: dict = field(default_factory=dict)


class PluginRegistry:
    """Manages plugin discovery, loading, and lifecycle."""

    def __init__(self) -> None:
        self._plugins: dict[str, PluginInfo] = {}
        self._hooks: dict[str, list[Callable]] = {
            "generation_start": [],
            "generation_complete": [],
            "task_created": [],
            "validation_complete": [],
            "evaluation_complete": [],
        }

    def register(self, plugin: Plugin, entry_point: str = "manual", config: dict | None = None) -> None:
        """Register a plugin instance."""
        if plugin.name in self._plugins:
            logger.warning("Plugin %s already registered, replacing", plugin.name)
        info = PluginInfo(plugin=plugin, entry_point=entry_point, config=config or {})
        self._plugins[plugin.name] = info
        plugin.initialize(info.config)
        self._register_hooks(plugin)
        logger.info("Registered plugin: %s (v%s)", plugin.name, plugin.version)

    def _register_hooks(self, plugin: Plugin) -> None:
        if isinstance(plugin, HookPlugin):
            for hook_name in self._hooks:
                hook_method = getattr(plugin, f"on_{hook_name}", None)
                if hook_method and callable(hook_method):
                    self._hooks[hook_name].append(hook_method)

    def unregister(self, name: str) -> bool:
        """Unregister a plugin."""
        if name not in self._plugins:
            return False
        info = self._plugins[name]
        info.plugin.shutdown()
        del self._plugins[name]
        logger.info("Unregistered plugin: %s", name)
        return True

    def get_plugin(self, name: str) -> Plugin | None:
        info = self._plugins.get(name)
        return info.plugin if info else None

    def get_provider_plugins(self) -> list[ProviderPlugin]:
        return [
            info.plugin for info in self._plugins.values()
            if isinstance(info.plugin, ProviderPlugin) and info.enabled
        ]

    def get_task_plugins(self) -> list[TaskPlugin]:
        return [
            info.plugin for info in self._plugins.values()
            if isinstance(info.plugin, TaskPlugin) and info.enabled
        ]

    def get_validator_plugins(self) -> list[ValidatorPlugin]:
        return [
            info.plugin for info in self._plugins.values()
            if isinstance(info.plugin, ValidatorPlugin) and info.enabled
        ]

    def trigger_hook(self, hook_name: str, *args: Any, **kwargs: Any) -> None:
        """Trigger all hooks for an event."""
        for hook in self._hooks.get(hook_name, []):
            try:
                hook(*args, **kwargs)
            except Exception as e:
                logger.error("Hook %s failed: %s", hook_name, e)

    def list_plugins(self) -> list[dict]:
        return [
            {
                "name": info.plugin.name,
                "version": info.plugin.version,
                "description": info.plugin.description,
                "type": type(info.plugin).__name__,
                "enabled": info.enabled,
                "entry_point": info.entry_point,
            }
            for info in self._plugins.values()
        ]


# ============================================================
# Entry Point Discovery
# ============================================================

def discover_plugins(registry: PluginRegistry, group: str = "pid_factory.plugins") -> int:
    """Discover and load plugins from entry points."""
    count = 0
    try:
        for entry_point in importlib.metadata.entry_points(group=group):
            try:
                plugin_class = entry_point.load()
                if inspect.isclass(plugin_class) and issubclass(plugin_class, Plugin) and plugin_class is not Plugin:
                    plugin = plugin_class()
                    registry.register(plugin, entry_point=entry_point.name)
                    count += 1
                    logger.info("Loaded plugin from entry point: %s", entry_point.name)
            except Exception as e:
                logger.error("Failed to load plugin %s: %s", entry_point.name, e)
    except Exception as e:
        logger.error("Plugin discovery failed: %s", e)
    return count


# ============================================================
# Plugin Configuration Model
# ============================================================

class PluginConfig(BaseModel):
    """Configuration for a plugin."""
    enabled: bool = True
    config: dict = field(default_factory=dict)


# ============================================================
# Global Registry Instance
# ============================================================

_global_registry: PluginRegistry | None = None


def get_plugin_registry() -> PluginRegistry:
    """Get the global plugin registry."""
    global _global_registry
    if _global_registry is None:
        _global_registry = PluginRegistry()
    return _global_registry


def init_plugins(config: dict[str, PluginConfig] | None = None) -> PluginRegistry:
    """Initialize the plugin system with optional configuration."""
    registry = get_plugin_registry()
    discover_plugins(registry)
    if config:
        for name, cfg in config.items():
            info = registry._plugins.get(name)
            if info:
                info.enabled = cfg.enabled
                info.config = cfg.config
    return registry