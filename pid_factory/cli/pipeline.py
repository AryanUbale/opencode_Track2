"""Headless pipeline runner used by Docker judging and local batch runs."""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pid_factory.core.config import Settings, get_settings
from pid_factory.core.exceptions import (
    AppError,
    ProviderConfigurationError,
    ResourceNotFoundError,
)
from pid_factory.core.logging import configure_logging
from pid_factory.schemas.evaluation import EvaluateRequest, EvaluationMode, ProviderName
from pid_factory.schemas.task import (
    GenerateDifficulty,
    GenerateRequest,
    RenderOptions,
    TaskType,
    TopologyFamily,
)
from pid_factory.services.analytics import FAILURE_LABELS, failure_category
from pid_factory.services.artifact_store import ArtifactStore
from pid_factory.services.evaluator_service import EvaluatorService
from pid_factory.services.generator_service import GenerationResult, GeneratorService
from pid_factory.services.renderer import PidRenderer
from pid_factory.services.repository import TaskRepository
from pid_factory.services.validator_service import ValidatorService

PROVIDER_LABELS = {
    ProviderName.OFFLINE: "Offline Simulator",
    ProviderName.GEMINI: "Google Gemini",
    ProviderName.OPENAI: "OpenAI",
    ProviderName.OPENROUTER: "OpenRouter",
}


@dataclass
class Runtime:
    settings: Settings
    store: ArtifactStore
    repository: TaskRepository
    renderer: PidRenderer
    generator: GeneratorService
    validator: ValidatorService
    evaluator: EvaluatorService


def _build_runtime(artifact_root: Path | None) -> Runtime:
    settings = get_settings()
    if artifact_root is not None:
        settings = Settings(artifact_root=artifact_root)
    configure_logging(settings.log_level, json_logs=False)
    store = ArtifactStore(settings.artifact_root)
    repository = TaskRepository(store)
    renderer = PidRenderer(settings.font_path)
    return Runtime(
        settings=settings,
        store=store,
        repository=repository,
        renderer=renderer,
        generator=GeneratorService(
            renderer, max_worlds=settings.max_worlds_per_request
        ),
        validator=ValidatorService(repository, renderer),
        evaluator=EvaluatorService(settings, repository),
    )


def _parse_task_types(raw: str) -> list[TaskType]:
    if raw.strip().lower() == "all":
        return list(TaskType)
    values: list[TaskType] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(TaskType(item))
        except ValueError as exc:
            raise SystemExit(f"unknown task type: {item}") from exc
    if not values:
        raise SystemExit("at least one task type is required")
    return list(dict.fromkeys(values))


def _parse_providers(raw: list[str] | None) -> list[ProviderName]:
    if not raw or raw == ["all"]:
        return list(ProviderName)
    providers: list[ProviderName] = []
    for item in raw:
        for token in item.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                providers.append(ProviderName(token))
            except ValueError as exc:
                raise SystemExit(f"unknown provider: {token}") from exc
    return list(dict.fromkeys(providers))


def _modes(raw: str) -> list[EvaluationMode]:
    if raw == "both":
        return [EvaluationMode.BLIND, EvaluationMode.VISION]
    return [EvaluationMode(raw)]


def _print_validation(reports) -> tuple[int, int]:
    passed = sum(1 for report in reports if report.verdict == "pass")
    failed = len(reports) - passed
    print(f"  validation: {passed} passed, {failed} failed")
    for report in reports:
        if report.verdict != "pass":
            failed_checks = [
                check.name for check in report.checks if not check.passed
            ]
            print(f"    FAIL {report.task_id}: {', '.join(failed_checks)}")
    return passed, failed


def _generation_report(result: GenerationResult) -> dict:
    return {
        "batch_id": result.batch_id,
        "seed": result.seed,
        "difficulty": result.difficulty_label,
        "world_count": len(result.worlds),
        "task_count": len(result.tasks),
        "duration_ms": round(result.duration_ms, 2),
        "tasks": [task.model_dump(mode="json") for task in result.tasks],
        "worlds": [world.world.model_dump(mode="json") for world in result.worlds],
        "created_at": datetime.now(UTC).isoformat(),
    }


def _failure_csv(results) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "provider",
            "model",
            "mode",
            "task_id",
            "task_type",
            "difficulty",
            "predicted",
            "ground_truth",
            "error_category",
            "error_label",
            "latency_ms",
        ]
    )
    for result in results:
        category = failure_category(result)
        if category == "correct":
            continue
        writer.writerow(
            [
                result.provider.value,
                result.model,
                result.mode.value,
                result.task_id,
                result.task_type.value,
                result.difficulty.value,
                result.extracted_answer or "",
                result.ground_truth_display,
                category,
                FAILURE_LABELS.get(category, category),
                f"{result.latency_ms:.2f}",
            ]
        )
    return buffer.getvalue()


async def _run_evaluations(
    runtime: Runtime,
    task_ids: list[str],
    providers: list[ProviderName],
    modes: list[EvaluationMode],
) -> list[dict]:
    outputs: list[dict] = []
    skipped: list[str] = []
    for provider in providers:
        if provider is not ProviderName.OFFLINE:
            key = runtime.settings.provider_keys().get(provider.value)
            if not key:
                skipped.append(provider.value)
                print(f"  skip {provider.value}: no API key configured")
                continue
        for mode in modes:
            label = f"{PROVIDER_LABELS[provider]} / {mode.value}"
            print(f"  running {label} on {len(task_ids)} tasks ...")
            try:
                response = await runtime.evaluator.evaluate(
                    EvaluateRequest(
                        task_ids=task_ids, provider=provider, mode=mode
                    )
                )
            except AppError as exc:
                print(f"  provider error: {exc.message}")
                skipped.append(f"{provider.value}:{mode.value}")
                continue
            summary = response.summary
            print(
                f"    accuracy={summary.accuracy:.3f} "
                f"({summary.correct}/{summary.evaluated}) "
                f"errors={summary.errored} avg_latency={summary.avg_latency_ms:.1f}ms"
            )
            outputs.append(
                {
                    "provider": provider.value,
                    "model": response.model,
                    "mode": mode.value,
                    "summary": summary.model_dump(mode="json"),
                    "warnings": response.warnings,
                    "results": [result.model_dump(mode="json") for result in response.results],
                }
            )
    if skipped:
        print(f"  skipped: {', '.join(skipped)}")
    return outputs


def _cmd_generate(runtime: Runtime, args: argparse.Namespace) -> int:
    render_opts = RenderOptions(
        background_color=args.render_bg,
        show_grid=args.render_grid,
        clutter_density=args.render_clutter,
        scan_tint_opacity=args.render_tint_opacity,
        scan_grain_opacity=args.render_grain_opacity,
        scan_blur_radius=args.render_blur,
        scan_rotation_deg=args.render_rotation,
        pipe_width=args.render_pipe_width,
    )
    request = GenerateRequest(
        worlds=args.worlds,
        difficulty=GenerateDifficulty(args.difficulty),
        seed=args.seed,
        task_types=_parse_task_types(args.types),
        topology_family=TopologyFamily(args.topology),
        pump_count=args.pump_count,
        tank_count=args.tank_count,
        valve_count=args.valve_count,
        junction_count=args.junction_count,
        sensor_count=args.sensor_count,
        render_options=render_opts,
    )
    print(f"generating {args.worlds} world(s) [{args.difficulty}] topology={args.topology} ...")
    result = runtime.generator.generate_batch(request)
    runtime.repository.save_generation(result)
    report_name = f"reports/generation_{result.batch_id}.json"
    runtime.store.write_json(report_name, _generation_report(result))
    print(
        f"generated {len(result.tasks)} tasks across {len(result.worlds)} worlds "
        f"in {result.duration_ms:.1f}ms"
    )
    print(f"artifacts: {runtime.settings.artifact_root}")
    print(f"report: {report_name}")
    return 0


def _cmd_validate(runtime: Runtime, args: argparse.Namespace) -> int:
    task_ids = args.task_id or [task.task_id for task in runtime.repository.all_tasks()]
    if not task_ids:
        print("no tasks available; run the generate command first")
        return 3
    reports = []
    for task_id in task_ids:
        try:
            report = runtime.validator.validate_task(task_id)
        except ResourceNotFoundError as exc:
            print(f"  error: {exc.message}")
            continue
        reports.append(report)
        mutation = report.mutation.valve_id if report.mutation else "-"
        print(
            f"  {task_id}: {report.verdict.upper()} "
            f"(answer={report.recomputed_answer.display if report.recomputed_answer else '?'}, "
            f"mutation={mutation})"
        )
    passed, failed = _print_validation(reports)
    report_name = (
        "reports/validation_summary_"
        f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    runtime.store.write_json(
        report_name,
        {
            "total": len(reports),
            "passed": passed,
            "failed": failed,
            "reports": [report.model_dump(mode="json") for report in reports],
        },
    )
    print(f"report: {report_name}")
    return 1 if failed else 0


async def _cmd_evaluate(runtime: Runtime, args: argparse.Namespace) -> int:
    task_ids = args.task_id or [task.task_id for task in runtime.repository.all_tasks()]
    if not task_ids:
        print("no tasks available; run the generate command first")
        return 3
    providers = [ProviderName(args.provider)]
    outputs = await _run_evaluations(runtime, task_ids, providers, _modes(args.mode))
    if not outputs:
        print("no evaluations completed")
        return 2
    report_name = args.output or (
        "reports/evaluation_"
        f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    runtime.store.write_json(report_name, {"evaluations": outputs})
    print(f"report: {report_name}")
    return 0


async def _cmd_all(runtime: Runtime, args: argparse.Namespace) -> int:
    render_opts = RenderOptions(
        background_color=args.render_bg,
        show_grid=args.render_grid,
        clutter_density=args.render_clutter,
        scan_tint_opacity=args.render_tint_opacity,
        scan_grain_opacity=args.render_grain_opacity,
        scan_blur_radius=args.render_blur,
        scan_rotation_deg=args.render_rotation,
        pipe_width=args.render_pipe_width,
    )
    request = GenerateRequest(
        worlds=args.worlds,
        difficulty=GenerateDifficulty(args.difficulty),
        seed=args.seed,
        task_types=_parse_task_types(args.types),
        topology_family=TopologyFamily(args.topology),
        pump_count=args.pump_count,
        tank_count=args.tank_count,
        valve_count=args.valve_count,
        junction_count=args.junction_count,
        sensor_count=args.sensor_count,
        render_options=render_opts,
    )
    print("=" * 72)
    print("P&ID VISUAL TASK FACTORY - FULL BENCHMARK PIPELINE")
    print("=" * 72)
    print(f"generating {args.worlds} world(s) [{args.difficulty}] topology={args.topology} ...")
    result = runtime.generator.generate_batch(request)
    runtime.repository.save_generation(result)
    print(f"  {len(result.tasks)} tasks across {len(result.worlds)} worlds")
    print(f"  seed={result.seed} batch={result.batch_id}")

    print("validating tasks (symbolic + mutation) ...")
    validation_reports = []
    for task in result.tasks:
        validation_reports.append(runtime.validator.validate_task(task.task_id))
    passed, failed = _print_validation(validation_reports)
    if failed and args.fail_on_validation:
        print("validation gate failed; refusing to benchmark")
        return 1

    providers = _parse_providers(args.providers)
    modes = _modes(args.modes)
    task_ids = [task.task_id for task in result.tasks]
    print("benchmarking ...")
    evaluations = await _run_evaluations(runtime, task_ids, providers, modes)

    all_results = []
    for evaluation in evaluations:
        for raw in evaluation["results"]:
            from pid_factory.schemas.evaluation import EvalResult

            all_results.append(EvalResult.model_validate(raw))

    report = {
        "report_version": "1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "run": {
            "batch_id": result.batch_id,
            "seed": result.seed,
            "difficulty": result.difficulty_label,
            "world_count": len(result.worlds),
            "task_count": len(result.tasks),
        },
        "validation": {
            "total": len(validation_reports),
            "passed": passed,
            "failed": failed,
            "reports": [
                report.model_dump(mode="json") for report in validation_reports
            ],
        },
        "evaluations": evaluations,
        "failure_taxonomy": FAILURE_LABELS,
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report_name = f"reports/benchmark_{stamp}.json"
    runtime.store.write_json(report_name, report)
    runtime.store.write_json("reports/benchmark_report.json", report)
    csv_name = f"reports/failures_{stamp}.csv"
    runtime.store.write_bytes(
        csv_name, _failure_csv(all_results).encode("utf-8")
    )
    runtime.store.write_bytes(
        "reports/latest_failures.csv", _failure_csv(all_results).encode("utf-8")
    )

    print("-" * 72)
    print("SUMMARY")
    print(f"  validation: {passed} passed / {failed} failed")
    for evaluation in evaluations:
        summary = evaluation["summary"]
        print(
            f"  {evaluation['provider']:<11} {evaluation['mode']:<7} "
            f"accuracy={summary['accuracy']:.3f} "
            f"({summary['correct']}/{summary['evaluated']}) "
            f"errors={summary['errored']}"
        )
    print(f"  report: {report_name}")
    print(f"  failures: {csv_name}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description="Deterministic P&ID visual task factory and VLM benchmark runner.",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Override the artifact directory (default: outputs/).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_generation_options(target: argparse.ArgumentParser) -> None:
        target.add_argument("--worlds", type=int, default=2)
        target.add_argument(
            "--difficulty",
            choices=[item.value for item in GenerateDifficulty],
            default="mixed",
        )
        target.add_argument("--seed", type=int, default=42)
        target.add_argument(
            "--types",
            default="all",
            help="Comma-separated task types or 'all'.",
        )
        # Topology options
        target.add_argument(
            "--topology",
            choices=[item.value for item in TopologyFamily],
            default="feed_transfer",
            help="Topology family: feed_transfer, recycle_loop, utility_station, series_parallel",
        )
        target.add_argument("--pump-count", type=int, default=2, choices=range(1, 5))
        target.add_argument("--tank-count", type=int, default=2, choices=range(1, 5))
        target.add_argument("--valve-count", type=int, default=9, choices=range(4, 17))
        target.add_argument("--junction-count", type=int, default=4, choices=range(2, 9))
        target.add_argument("--sensor-count", type=int, default=3, choices=range(2, 7))
        # Render options
        target.add_argument("--render-bg", default="#FFFFFF", help="Background color (hex)")
        target.add_argument("--render-grid", action="store_true", help="Show grid")
        target.add_argument("--render-clutter", type=float, default=0.0, help="Clutter density 0-1")
        target.add_argument("--render-tint-opacity", type=float, default=0.0, help="Scan tint opacity 0-1")
        target.add_argument("--render-grain-opacity", type=float, default=0.0, help="Scan grain opacity 0-1")
        target.add_argument("--render-blur", type=float, default=0.0, help="Gaussian blur radius")
        target.add_argument("--render-rotation", type=float, default=0.0, help="Rotation degrees")
        target.add_argument("--render-pipe-width", type=int, default=4, help="Pipe line width")

    generate = sub.add_parser("generate", help="Generate and persist tasks only.")
    add_generation_options(generate)

    validate = sub.add_parser("validate", help="Validate tasks and run mutations.")
    validate.add_argument("--task-id", action="append", default=None)

    evaluate = sub.add_parser("evaluate", help="Evaluate tasks with one provider.")
    evaluate.add_argument(
        "--provider",
        choices=[item.value for item in ProviderName],
        default="offline",
    )
    evaluate.add_argument("--mode", choices=["vision", "blind", "both"], default="both")
    evaluate.add_argument("--task-id", action="append", default=None)
    evaluate.add_argument("--output", default=None)

    all_cmd = sub.add_parser(
        "all", help="Generate, validate, then run blind + vision benchmarks."
    )
    add_generation_options(all_cmd)
    all_cmd.add_argument(
        "--providers",
        nargs="+",
        default=["offline"],
        help="Providers to run: offline, gemini, openai, openrouter, all.",
    )
    all_cmd.add_argument(
        "--modes", choices=["vision", "blind", "both"], default="both"
    )
    all_cmd.add_argument(
        "--fail-on-validation",
        action="store_true",
        help="Exit non-zero if any mutation test fails.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    runtime = _build_runtime(args.artifact_root)
    try:
        if args.command == "generate":
            return _cmd_generate(runtime, args)
        if args.command == "validate":
            return _cmd_validate(runtime, args)
        if args.command == "evaluate":
            return asyncio.run(_cmd_evaluate(runtime, args))
        if args.command == "all":
            return asyncio.run(_cmd_all(runtime, args))
        parser.error("unknown command")
    except AppError as exc:
        print(f"error [{exc.code}]: {exc.message}", file=sys.stderr)
        if isinstance(exc, ProviderConfigurationError):
            return 2
        return 3
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    return 0


__all__ = ["build_parser", "main"]
