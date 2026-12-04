"""Aggregation utilities for benchmark summaries."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

from pid_factory.schemas.evaluation import EvalResult, EvalSummary, GroupStats


def _group_stats(
    results: list[EvalResult], key_fn: Callable[[EvalResult], str]
) -> list[GroupStats]:
    buckets: dict[str, list[EvalResult]] = defaultdict(list)
    for result in results:
        buckets[key_fn(result)].append(result)
    stats: list[GroupStats] = []
    for key in sorted(buckets):
        bucket = buckets[key]
        evaluated = [item for item in bucket if item.status == "ok"]
        correct = sum(1 for item in evaluated if item.correct is True)
        errored = len(bucket) - len(evaluated)
        accuracy = round(correct / len(evaluated), 4) if evaluated else 0.0
        stats.append(
            GroupStats(
                key=key,
                total=len(bucket),
                evaluated=len(evaluated),
                correct=correct,
                errored=errored,
                accuracy=accuracy,
            )
        )
    return stats


def summarize_eval_results(results: list[EvalResult]) -> EvalSummary:
    evaluated = [item for item in results if item.status == "ok"]
    correct = sum(1 for item in evaluated if item.correct is True)
    errored = len(results) - len(evaluated)
    latency = [item.latency_ms for item in evaluated]
    return EvalSummary(
        total=len(results),
        evaluated=len(evaluated),
        correct=correct,
        errored=errored,
        accuracy=round(correct / len(evaluated), 4) if evaluated else 0.0,
        avg_latency_ms=round(sum(latency) / len(latency), 2) if latency else 0.0,
        by_mode=_group_stats(results, lambda item: item.mode.value),
        by_difficulty=_group_stats(results, lambda item: item.difficulty.value),
        by_task_type=_group_stats(results, lambda item: item.task_type.value),
    )


def failure_category(result: EvalResult) -> str:
    """Stable failure taxonomy used by the Findings explorer."""
    if result.status == "error":
        return "provider_or_timeout"
    if result.correct is not False:
        return "correct"
    task_type = result.task_type.value
    if result.extracted_answer is None:
        return "answer_format_failure"
    if task_type == "flow_reachability":
        return "path_tracing_error"
    if task_type == "fault_isolation":
        return "fault_isolation_error"
    if task_type == "conditional_counting":
        truth = str(result.ground_truth_display).strip()
        predicted = str(result.extracted_answer).strip()
        if truth.isdigit() and predicted.isdigit() and abs(int(truth) - int(predicted)) == 1:
            return "off_by_one_count"
        return "counting_error"
    if task_type == "compliance_check":
        return "compliance_mismatch"
    return "unknown_error"


FAILURE_LABELS: dict[str, str] = {
    "path_tracing_error": "Multi-hop path tracing / reachability error",
    "fault_isolation_error": "Fault isolation / valve identification error",
    "off_by_one_count": "Incident-edge counting error (off by one)",
    "counting_error": "Incident-edge counting error",
    "compliance_mismatch": "Compliance / instrument mapping error",
    "answer_format_failure": "Answer format / refusal",
    "provider_or_timeout": "Provider failure or timeout",
    "unknown_error": "Unclassified failure",
}
