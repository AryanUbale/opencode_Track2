"""SQLite database layer with SQLAlchemy.

Replaces the file-based JSON artifact store with a proper relational database
supporting transactions, migrations, and concurrent access.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    func,
    select,
)
from sqlalchemy.dialects.sqlite import JSON as SQLiteJSON
from sqlalchemy.orm import (
    DeclarativeBase,
    Session,
    relationship,
    sessionmaker,
)

from pid_factory.core.config import Settings


class Base(DeclarativeBase):
    pass


class Batch(Base):
    __tablename__ = "batches"
    id = Column(String, primary_key=True)
    seed = Column(Integer, nullable=False)
    difficulty = Column(String, nullable=False)
    topology_family = Column(String, nullable=False, default="feed_transfer")
    world_count = Column(Integer, nullable=False)
    task_count = Column(Integer, nullable=False)
    duration_ms = Column(Float, nullable=False)
    config = Column(SQLiteJSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    worlds = relationship("World", back_populates="batch", cascade="all, delete-orphan")
    tasks = relationship("Task", back_populates="batch", cascade="all, delete-orphan")


class World(Base):
    __tablename__ = "worlds"
    id = Column(String, primary_key=True)
    batch_id = Column(String, ForeignKey("batches.id"), nullable=False, index=True)
    seed = Column(Integer, nullable=False)
    difficulty = Column(String, nullable=False)
    canvas_width = Column(Integer, nullable=False)
    canvas_height = Column(Integer, nullable=False)
    image_png = Column(Text, nullable=True)  # base64 encoded
    image_sha256 = Column(String, nullable=True)
    world_metadata = Column(SQLiteJSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    batch = relationship("Batch", back_populates="worlds")
    tasks = relationship("Task", back_populates="world", cascade="all, delete-orphan")
    edges = relationship("WorldEdge", back_populates="world", cascade="all, delete-orphan")
    nodes = relationship("WorldNode", back_populates="world", cascade="all, delete-orphan")
    validations = relationship("Validation", back_populates="world", cascade="all, delete-orphan")


class WorldNode(Base):
    __tablename__ = "world_nodes"
    id = Column(Integer, primary_key=True, autoincrement=True)
    world_id = Column(String, ForeignKey("worlds.id"), nullable=False, index=True)
    node_id = Column(String, nullable=False)
    kind = Column(String, nullable=False)
    x = Column(Float, nullable=False)
    y = Column(Float, nullable=False)
    valve_state = Column(String, nullable=True)
    orientation = Column(String, nullable=True)
    attached_edge_id = Column(String, nullable=True)
    instrument_type = Column(String, nullable=True)

    world = relationship("World", back_populates="nodes")


class WorldEdge(Base):
    __tablename__ = "world_edges"
    id = Column(Integer, primary_key=True, autoincrement=True)
    world_id = Column(String, ForeignKey("worlds.id"), nullable=False, index=True)
    edge_id = Column(String, nullable=False)
    source = Column(String, nullable=False)
    target = Column(String, nullable=False)
    route = Column(SQLiteJSON, nullable=False)

    world = relationship("World", back_populates="edges")


class Task(Base):
    __tablename__ = "tasks"
    id = Column(String, primary_key=True)
    batch_id = Column(String, ForeignKey("batches.id"), nullable=False, index=True)
    world_id = Column(String, ForeignKey("worlds.id"), nullable=False, index=True)
    task_type = Column(String, nullable=False)
    difficulty = Column(String, nullable=False)
    seed = Column(Integer, nullable=False)
    question = Column(Text, nullable=False)
    query = Column(SQLiteJSON, nullable=False)
    ground_truth = Column(SQLiteJSON, nullable=False)
    image_path = Column(String, nullable=True)
    image_url = Column(String, nullable=True)
    image_sha256 = Column(String, nullable=True)
    generation_notes = Column(Text, nullable=True)
    task_metadata = Column(SQLiteJSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    batch = relationship("Batch", back_populates="tasks")
    world = relationship("World", back_populates="tasks")
    validations = relationship("Validation", back_populates="task", cascade="all, delete-orphan")
    evaluations = relationship("Evaluation", back_populates="task", cascade="all, delete-orphan")


class Validation(Base):
    __tablename__ = "validations"
    id = Column(String, primary_key=True)
    task_id = Column(String, ForeignKey("tasks.id"), nullable=False, index=True)
    world_id = Column(String, ForeignKey("worlds.id"), nullable=False, index=True)
    verdict = Column(String, nullable=False)
    checks = Column(SQLiteJSON, nullable=False)
    mutation = Column(SQLiteJSON, nullable=True)
    recomputed_answer = Column(SQLiteJSON, nullable=True)
    duration_ms = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    task = relationship("Task", back_populates="validations")
    world = relationship("World", back_populates="validations")


class Evaluation(Base):
    __tablename__ = "evaluations"
    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(String, ForeignKey("tasks.id"), nullable=False, index=True)
    evaluation_batch_id = Column(String, ForeignKey("evaluation_batches.id"), nullable=False, index=True)
    provider = Column(String, nullable=False)
    model = Column(String, nullable=False)
    mode = Column(String, nullable=False)
    extracted_answer = Column(String, nullable=True)
    ground_truth_display = Column(String, nullable=False)
    status = Column(String, nullable=False)
    correct = Column(Integer, nullable=True)  # 0/1/NULL
    error_type = Column(String, nullable=True)
    error_message = Column(Text, nullable=True)
    predicted_raw = Column(Text, nullable=True)
    latency_ms = Column(Float, nullable=False)
    simulated = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    task = relationship("Task", back_populates="evaluations")
    batch = relationship("EvaluationBatch", back_populates="evaluations")


class EvaluationBatch(Base):
    __tablename__ = "evaluation_batches"
    id = Column(String, primary_key=True)
    provider = Column(String, nullable=False)
    model = Column(String, nullable=False)
    mode = Column(String, nullable=False)
    summary = Column(SQLiteJSON, nullable=False)
    warnings = Column(SQLiteJSON, nullable=True)
    results = Column(SQLiteJSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    evaluations = relationship("Evaluation", back_populates="batch", cascade="all, delete-orphan")


# Indexes
Index("ix_tasks_batch_type_diff", Task.batch_id, Task.task_type, Task.difficulty)
Index("ix_evaluations_batch_provider_mode", Evaluation.evaluation_batch_id, Evaluation.provider, Evaluation.mode)
Index("ix_validations_task", Validation.task_id)


class Database:
    """High-level database interface."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        db_path = settings.artifact_root / "pid_factory.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)

        self.engine = create_engine(
            f"sqlite:///{db_path}",
            echo=False,
            pool_pre_ping=True,
            connect_args={"check_same_thread": False},
        )
        self._create_tables()
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)

    def _create_tables(self) -> None:
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        session = self.Session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    # --- Batch operations ---

    def save_batch(self, batch_data: dict) -> None:
        with self.session() as session:
            batch = Batch(
                id=batch_data["batch_id"],
                seed=batch_data["seed"],
                difficulty=batch_data.get("difficulty", "mixed"),
                topology_family=batch_data.get("topology_family", "feed_transfer"),
                world_count=batch_data.get("world_count", 0),
                task_count=batch_data.get("task_count", 0),
                duration_ms=batch_data.get("duration_ms", 0),
                config=batch_data.get("config"),
            )
            session.add(batch)

    def get_batch(self, batch_id: str) -> dict | None:
        with self.session() as session:
            batch = session.get(Batch, batch_id)
            if not batch:
                return None
            return {
                "batch_id": batch.id,
                "seed": batch.seed,
                "difficulty": batch.difficulty,
                "topology_family": batch.topology_family,
                "world_count": batch.world_count,
                "task_count": batch.task_count,
                "duration_ms": batch.duration_ms,
                "config": batch.config,
                "created_at": batch.created_at.isoformat() if batch.created_at else None,
            }

    def list_batches(self, limit: int = 50, offset: int = 0) -> list[dict]:
        with self.session() as session:
            stmt = select(Batch).order_by(Batch.created_at.desc()).limit(limit).offset(offset)
            return [
                {
                    "batch_id": b.id,
                    "seed": b.seed,
                    "difficulty": b.difficulty,
                    "world_count": b.world_count,
                    "task_count": b.task_count,
                    "created_at": b.created_at.isoformat() if b.created_at else None,
                }
                for b in session.scalars(stmt)
            ]

    # --- World operations ---

    def save_world(self, world_data: dict) -> None:
        with self.session() as session:
            world = World(
                id=world_data["world_id"],
                batch_id=world_data["batch_id"],
                seed=world_data["seed"],
                difficulty=world_data["difficulty"],
                canvas_width=world_data["canvas"]["width"],
                canvas_height=world_data["canvas"]["height"],
                image_png=world_data.get("image_png"),
                image_sha256=world_data.get("image_sha256"),
                metadata=world_data.get("metadata"),
            )
            session.add(world)

    def get_world(self, world_id: str) -> dict | None:
        with self.session() as session:
            world = session.get(World, world_id)
            if not world:
                return None
            return {
                "world_id": world.id,
                "batch_id": world.batch_id,
                "seed": world.seed,
                "difficulty": world.difficulty,
                "canvas": {"width": world.canvas_width, "height": world.canvas_height},
                "image_png": world.image_png,
                "image_sha256": world.image_sha256,
                "metadata": world.metadata,
                "created_at": world.created_at.isoformat() if world.created_at else None,
            }

    # --- Task operations ---

    def save_task(self, task_data: dict) -> None:
        with self.session() as session:
            task = Task(
                id=task_data["task_id"],
                batch_id=task_data["batch_id"],
                world_id=task_data["world_id"],
                task_type=task_data["task_type"],
                difficulty=task_data["difficulty"],
                seed=task_data["seed"],
                question=task_data["question"],
                query=task_data["query"],
                ground_truth=task_data["ground_truth"],
                image_path=task_data.get("image_path"),
                image_url=task_data.get("image_url"),
                image_sha256=task_data.get("image_sha256"),
                generation_notes=task_data.get("generation_notes"),
                metadata=task_data.get("metadata"),
            )
            session.add(task)

    def get_task(self, task_id: str) -> dict | None:
        with self.session() as session:
            task = session.get(Task, task_id)
            if not task:
                return None
            return {
                "task_id": task.id,
                "batch_id": task.batch_id,
                "world_id": task.world_id,
                "task_type": task.task_type,
                "difficulty": task.difficulty,
                "seed": task.seed,
                "question": task.question,
                "query": task.query,
                "ground_truth": task.ground_truth,
                "image_path": task.image_path,
                "image_url": task.image_url,
                "image_sha256": task.image_sha256,
                "generation_notes": task.generation_notes,
                "metadata": task.metadata,
                "created_at": task.created_at.isoformat() if task.created_at else None,
            }

    def list_tasks(
        self,
        limit: int = 50,
        offset: int = 0,
        batch_id: str | None = None,
        task_type: str | None = None,
        difficulty: str | None = None,
    ) -> tuple[int, list[dict]]:
        with self.session() as session:
            stmt = select(Task)
            if batch_id:
                stmt = stmt.where(Task.batch_id == batch_id)
            if task_type:
                stmt = stmt.where(Task.task_type == task_type)
            if difficulty:
                stmt = stmt.where(Task.difficulty == difficulty)

            # Count total
            count_stmt = select(func.count()).select_from(Task)
            if batch_id:
                count_stmt = count_stmt.where(Task.batch_id == batch_id)
            if task_type:
                count_stmt = count_stmt.where(Task.task_type == task_type)
            if difficulty:
                count_stmt = count_stmt.where(Task.difficulty == difficulty)
            total = session.scalar(count_stmt) or 0

            # Get items
            stmt = stmt.order_by(Task.created_at.desc()).limit(limit).offset(offset)
            items = []
            for task in session.scalars(stmt):
                items.append({
                    "task_id": task.id,
                    "batch_id": task.batch_id,
                    "world_id": task.world_id,
                    "task_type": task.task_type,
                    "difficulty": task.difficulty,
                    "question": task.question,
                    "answer_display": task.ground_truth.get("display", ""),
                    "image_url": task.image_url,
                    "created_at": task.created_at.isoformat() if task.created_at else None,
                    "validation_verdict": None,  # Would need join
                })
            return total, items

    # --- Validation operations ---

    def save_validation(self, validation_data: dict) -> None:
        with self.session() as session:
            val = Validation(
                id=validation_data["validation_id"],
                task_id=validation_data["task_id"],
                world_id=validation_data["world_id"],
                verdict=validation_data["verdict"],
                checks=validation_data["checks"],
                mutation=validation_data.get("mutation"),
                recomputed_answer=validation_data.get("recomputed_answer"),
                duration_ms=validation_data["duration_ms"],
            )
            session.add(val)

    def get_validation(self, task_id: str) -> dict | None:
        with self.session() as session:
            stmt = select(Validation).where(Validation.task_id == task_id).order_by(Validation.created_at.desc())
            val = session.scalars(stmt).first()
            if not val:
                return None
            return {
                "validation_id": val.id,
                "task_id": val.task_id,
                "world_id": val.world_id,
                "verdict": val.verdict,
                "checks": val.checks,
                "mutation": val.mutation,
                "recomputed_answer": val.recomputed_answer,
                "duration_ms": val.duration_ms,
                "created_at": val.created_at.isoformat() if val.created_at else None,
            }

    def list_validations(self, limit: int = 50, offset: int = 0) -> tuple[int, list[dict]]:
        with self.session() as session:
            stmt = select(Validation).order_by(Validation.created_at.desc()).limit(limit).offset(offset)
            count_stmt = select(func.count()).select_from(Validation)
            total = session.scalar(count_stmt) or 0
            items = []
            for val in session.scalars(stmt):
                items.append({
                    "validation_id": val.id,
                    "task_id": val.task_id,
                    "verdict": val.verdict,
                    "created_at": val.created_at.isoformat() if val.created_at else None,
                })
            return total, items

    # --- Evaluation operations ---

    def save_evaluation_batch(self, batch_data: dict) -> None:
        with self.session() as session:
            batch = EvaluationBatch(
                id=batch_data["evaluation_batch_id"],
                provider=batch_data["provider"],
                model=batch_data["model"],
                mode=batch_data["mode"],
                summary=batch_data["summary"],
                warnings=batch_data.get("warnings"),
                results=batch_data.get("results"),
            )
            session.add(batch)

    def save_evaluations(self, evaluations: list[dict]) -> None:
        with self.session() as session:
            for ev in evaluations:
                e = Evaluation(
                    task_id=ev["task_id"],
                    evaluation_batch_id=ev["evaluation_batch_id"],
                    provider=ev["provider"],
                    model=ev["model"],
                    mode=ev["mode"],
                    extracted_answer=ev.get("extracted_answer"),
                    ground_truth_display=ev["ground_truth_display"],
                    status=ev["status"],
                    correct=1 if ev.get("correct") else (0 if ev.get("correct") is False else None),
                    error_type=ev.get("error_type"),
                    error_message=ev.get("error_message"),
                    predicted_raw=ev.get("predicted_raw"),
                    latency_ms=ev["latency_ms"],
                    simulated=1 if ev.get("simulated") else 0,
                )
                session.add(e)

    def get_evaluation_batch(self, batch_id: str) -> dict | None:
        with self.session() as session:
            batch = session.get(EvaluationBatch, batch_id)
            if not batch:
                return None
            return {
                "evaluation_batch_id": batch.id,
                "provider": batch.provider,
                "model": batch.model,
                "mode": batch.mode,
                "summary": batch.summary,
                "warnings": batch.warnings,
                "results": batch.results,
                "created_at": batch.created_at.isoformat() if batch.created_at else None,
            }

    def list_evaluation_batches(self, limit: int = 50, offset: int = 0) -> tuple[int, list[dict]]:
        with self.session() as session:
            stmt = select(EvaluationBatch).order_by(EvaluationBatch.created_at.desc()).limit(limit).offset(offset)
            count_stmt = select(func.count()).select_from(EvaluationBatch)
            total = session.scalar(count_stmt) or 0
            items = []
            for batch in session.scalars(stmt):
                items.append({
                    "evaluation_batch_id": batch.id,
                    "provider": batch.provider,
                    "model": batch.model,
                    "mode": batch.mode,
                    "created_at": batch.created_at.isoformat() if batch.created_at else None,
                })
            return total, items

    def get_results(
        self,
        limit: int = 100,
        offset: int = 0,
        provider: str | None = None,
        mode: str | None = None,
        difficulty: str | None = None,
        task_type: str | None = None,
    ) -> tuple[int, list[dict]]:
        with self.session() as session:
            stmt = select(Evaluation).join(Task, Evaluation.task_id == Task.id)
            if provider:
                stmt = stmt.where(Evaluation.provider == provider)
            if mode:
                stmt = stmt.where(Evaluation.mode == mode)
            if difficulty:
                stmt = stmt.where(Task.difficulty == difficulty)
            if task_type:
                stmt = stmt.where(Task.task_type == task_type)

            count_stmt = select(func.count()).select_from(
                select(Evaluation).join(Task, Evaluation.task_id == Task.id).subquery()
            )
            if provider:
                count_stmt = count_stmt.where(Evaluation.provider == provider)
            if mode:
                count_stmt = count_stmt.where(Evaluation.mode == mode)
            if difficulty:
                count_stmt = count_stmt.where(Task.difficulty == difficulty)
            if task_type:
                count_stmt = count_stmt.where(Task.task_type == task_type)
            total = session.scalar(count_stmt) or 0

            stmt = stmt.order_by(Evaluation.created_at.desc()).limit(limit).offset(offset)
            items = []
            for ev in session.scalars(stmt):
                items.append({
                    "provider": ev.provider,
                    "model": ev.model,
                    "mode": ev.mode,
                    "task_id": ev.task_id,
                    "task_type": ev.task.task_type if ev.task else None,
                    "difficulty": ev.task.difficulty if ev.task else None,
                    "extracted_answer": ev.extracted_answer,
                    "ground_truth_display": ev.ground_truth_display,
                    "status": ev.status,
                    "correct": bool(ev.correct) if ev.correct is not None else None,
                    "error_type": ev.error_type,
                    "error_message": ev.error_message,
                    "predicted_raw": ev.predicted_raw,
                    "latency_ms": ev.latency_ms,
                    "created_at": ev.created_at.isoformat() if ev.created_at else None,
                    "simulated": bool(ev.simulated),
                })
            return total, items