"""Strict symbolic answer extraction and LLM-independent grading.

The parser only ever consumes the model's *text*; the correctness decision is
always made against a freshly computed symbolic ground truth. No model is used
as a judge.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pid_factory.schemas.evaluation import EvaluationMode
from pid_factory.schemas.task import AnswerKind, GroundTruth, TaskRecord, TaskType
from pid_factory.services.semantics import solve_task


@dataclass(frozen=True)
class ExtractedAnswer:
    value: str | None
    parser: str
    raw_marker: str | None


@dataclass(frozen=True)
class GradeOutcome:
    correct: bool
    extracted: ExtractedAnswer
    expected: GroundTruth | None
    error_type: str | None


_FINAL_BOOL = re.compile(
    r"FINAL\s*ANSWER\s*[:\-]?\s*\**\s*(YES|NO)\b", re.IGNORECASE
)
_FINAL_INT = re.compile(r"FINAL\s*ANSWER\s*[:\-]?\s*\**\s*(-?\d+)", re.IGNORECASE)
_FINAL_VALVE = re.compile(
    r"FINAL\s*ANSWER\s*[:\-]?\s*\**\s*(V[-–]?\d{1,3})\b", re.IGNORECASE
)
_FINAL_SENSOR = re.compile(
    r"FINAL\s*ANSWER\s*[:\-]?\s*\**\s*(S[-–]?\d{1,3})\b", re.IGNORECASE
)

_ANY_VALVE = re.compile(r"\b(V[-–]?\d{1,3})\b", re.IGNORECASE)
_ANY_SENSOR = re.compile(r"\b(S[-–]?\d{1,3})\b", re.IGNORECASE)
_ANY_BOOL = re.compile(r"\b(YES|NO)\b", re.IGNORECASE)


def _normalize_id(value: str) -> str:
    return value.replace("–", "-").replace("—", "-").upper()


def extract_answer(task: TaskRecord, raw_text: str) -> ExtractedAnswer:
    text = (raw_text or "").replace("\u00a0", " ").strip()
    kind = task.ground_truth.kind

    if kind is AnswerKind.BOOLEAN:
        matches = _FINAL_BOOL.findall(text)
        if matches:
            return ExtractedAnswer(
                value=matches[-1].upper(), parser="final_marker", raw_marker=matches[-1]
            )
        fallback = _ANY_BOOL.findall(text[-500:])
        if fallback:
            return ExtractedAnswer(
                value=fallback[-1].upper(), parser="fallback_token", raw_marker=fallback[-1]
            )
        return ExtractedAnswer(None, "not_found", None)

    if kind is AnswerKind.INTEGER:
        matches = _FINAL_INT.findall(text)
        if matches:
            return ExtractedAnswer(
                value=str(int(matches[-1])), parser="final_marker", raw_marker=matches[-1]
            )
        trailing = re.findall(r"\b(\d{1,2})\b", text[-300:])
        if trailing:
            return ExtractedAnswer(
                value=str(int(trailing[-1])), parser="fallback_token", raw_marker=trailing[-1]
            )
        return ExtractedAnswer(None, "not_found", None)

    if kind is AnswerKind.VALVE_ID:
        matches = _FINAL_VALVE.findall(text)
        if matches:
            value = _normalize_id(matches[-1])
            return ExtractedAnswer(value, "final_marker", matches[-1])
        fallback = _ANY_VALVE.findall(text[-400:])
        if fallback:
            value = _normalize_id(fallback[-1])
            return ExtractedAnswer(value, "fallback_token", fallback[-1])
        return ExtractedAnswer(None, "not_found", None)

    if kind is AnswerKind.SENSOR_ID:
        matches = _FINAL_SENSOR.findall(text)
        if matches:
            value = _normalize_id(matches[-1])
            return ExtractedAnswer(value, "final_marker", matches[-1])
        fallback = _ANY_SENSOR.findall(text[-400:])
        if fallback:
            value = _normalize_id(fallback[-1])
            return ExtractedAnswer(value, "fallback_token", fallback[-1])
        return ExtractedAnswer(None, "not_found", None)

    return ExtractedAnswer(None, "unsupported_answer_kind", None)


def _error_type(task: TaskRecord, extracted: ExtractedAnswer, expected: GroundTruth | None) -> str:
    if extracted.value is None:
        return "answer_format_failure"
    if expected is None:
        return "invalid_task_definition"
    if task.task_type is TaskType.FLOW_REACHABILITY:
        return "path_tracing_error"
    if task.task_type is TaskType.FAULT_ISOLATION:
        return "fault_isolation_error"
    if task.task_type is TaskType.CONDITIONAL_COUNTING:
        try:
            if abs(int(extracted.value) - int(expected.value)) == 1:
                return "off_by_one_count"
        except (TypeError, ValueError):
            pass
        return "counting_error"
    if task.task_type is TaskType.COMPLIANCE_CHECK:
        return "compliance_mismatch"
    return "unknown_error"


def grade_response(task: TaskRecord, raw_text: str) -> GradeOutcome:
    extracted = extract_answer(task, raw_text)
    expected = solve_task(task)
    if extracted.value is None or expected is None:
        return GradeOutcome(
            correct=False,
            extracted=extracted,
            expected=expected,
            error_type=_error_type(task, extracted, expected),
        )

    if expected.kind is AnswerKind.BOOLEAN:
        correct = extracted.value == expected.normalized()
    elif expected.kind is AnswerKind.INTEGER:
        try:
            correct = int(extracted.value) == int(expected.value)
        except (TypeError, ValueError):
            correct = False
    else:
        correct = extracted.value == expected.normalized()

    return GradeOutcome(
        correct=correct,
        extracted=extracted,
        expected=expected,
        error_type=None if correct else _error_type(task, extracted, expected),
    )


def build_prompt(task: TaskRecord, mode: EvaluationMode) -> str:
    format_hint = {
        AnswerKind.BOOLEAN: "YES or NO",
        AnswerKind.INTEGER: "a single integer",
        AnswerKind.VALVE_ID: "one valve ID such as V-03",
        AnswerKind.SENSOR_ID: "one instrument ID such as S-02",
    }[task.ground_truth.kind]

    preamble = (
        "You are an expert process engineer reading a Piping & Instrumentation "
        "Diagram (P&ID). Read the drawing carefully: valve state is encoded by "
        "the symbol (green bow-tie = OPEN, red barred bow-tie = CLOSED); pipes "
        "crossing without a junction dot are NOT connected.\n"
    )
    if mode is EvaluationMode.BLIND:
        preamble = (
            "You are an expert process engineer. You do NOT have access to the "
            "drawing; answer the question from the text alone. Explicitly reason "
            "about what cannot be verified without the image, then give your best "
            "guess.\n"
        )

    return (
        f"{preamble}\n"
        f"QUESTION:\n{task.question}\n\n"
        "Show brief reasoning, then finish with exactly one final line in the "
        f"format:\nFINAL ANSWER: <{format_hint}>\n"
    )
