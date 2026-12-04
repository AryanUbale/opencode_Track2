"""Filesystem artifact store with atomic writes and path-traversal protection."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

from pid_factory.core.exceptions import ArtifactError

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{2,120}$")
_SAFE_REL = re.compile(r"^[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*$")


class ArtifactStore:
    """Single owner of the outputs/ directory tree."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.tasks_dir = self.root / "tasks"
        self.worlds_dir = self.root / "worlds"
        self.images_dir = self.root / "images"
        self.mutants_dir = self.root / "mutants"
        self.reports_dir = self.root / "reports"
        self.validations_dir = self.reports_dir / "validations"
        self.evaluations_dir = self.reports_dir / "evaluations"
        self.failures_dir = self.reports_dir / "failures"
        self._lock = threading.RLock()
        self.ensure_dirs()

    def ensure_dirs(self) -> None:
        for directory in (
            self.tasks_dir,
            self.worlds_dir,
            self.images_dir,
            self.mutants_dir,
            self.reports_dir,
            self.validations_dir,
            self.evaluations_dir,
            self.failures_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def safe_id(self, value: str) -> str:
        if not _SAFE_ID.match(value) or ".." in value:
            raise ArtifactError("invalid artifact identifier")
        return value

    def resolve(self, relative: str) -> Path:
        normalized = relative.replace("\\", "/").lstrip("/")
        if not _SAFE_REL.match(normalized) or ".." in normalized.split("/"):
            raise ArtifactError("invalid artifact path")
        target = (self.root / normalized).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise ArtifactError("artifact path escapes storage root") from exc
        return target

    def exists(self, relative: str) -> bool:
        return self.resolve(relative).is_file()

    def read_bytes(self, relative: str) -> bytes:
        target = self.resolve(relative)
        try:
            return target.read_bytes()
        except OSError as exc:
            raise ArtifactError(f"unable to read artifact {relative}") from exc

    def read_json(self, relative: str) -> dict[str, Any]:
        raw = self.read_bytes(relative)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"invalid JSON artifact {relative}") from exc
        if not isinstance(payload, dict):
            raise ArtifactError(f"JSON artifact {relative} is not an object")
        return payload

    def write_bytes(self, relative: str, data: bytes) -> str:
        with self._lock:
            target = self.resolve(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=target.parent, delete=False, suffix=".tmp"
                ) as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                    temporary = handle.name
                os.replace(temporary, target)
            except OSError as exc:
                if temporary:
                    Path(temporary).unlink(missing_ok=True)
                raise ArtifactError(f"unable to write artifact {relative}") from exc
        return relative

    def write_json(self, relative: str, payload: dict[str, Any]) -> str:
        data = json.dumps(
            payload, indent=2, ensure_ascii=True, default=str
        ).encode("utf-8")
        return self.write_bytes(relative, data)

    def append_jsonl(self, relative: str, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=True, default=str) + "\n"
        with self._lock:
            target = self.resolve(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with target.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
                    os.fsync(handle.fileno())
            except OSError as exc:
                raise ArtifactError(f"unable to append artifact {relative}") from exc

    def read_jsonl(self, relative: str, *, max_records: int = 50_000) -> list[dict[str, Any]]:
        target = self.resolve(relative)
        if not target.exists():
            return []
        records: list[dict[str, Any]] = []
        try:
            with target.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(payload, dict):
                        records.append(payload)
                    if len(records) >= max_records:
                        break
        except OSError as exc:
            raise ArtifactError(f"unable to read artifact {relative}") from exc
        return records

    def list_files(self, directory: Path, pattern: str = "*.json") -> list[Path]:
        with self._lock:
            if not directory.exists():
                return []
            return sorted(directory.glob(pattern))
