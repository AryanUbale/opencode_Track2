"""Strict answer parsing and deterministic grading."""

from __future__ import annotations

from pid_factory.schemas.evaluation import EvaluationMode
from pid_factory.schemas.task import AnswerKind, GroundTruth, TaskType
from pid_factory.services.grading import build_prompt, extract_answer, grade_response
from pid_factory.services.semantics import solve_task


def _task(batch, task_type: TaskType):
    return next(task for task in batch.tasks if task.task_type is task_type)


def test_boolean_final_marker_is_case_insensitive(batch) -> None:
    task = _task(batch, TaskType.FLOW_REACHABILITY)
    text = "The route is open.\nFINAL ANSWER: yes"
    outcome = grade_response(task, text)
    assert outcome.correct is True
    assert outcome.extracted.value == "YES"
    assert outcome.extracted.parser == "final_marker"


def test_last_final_marker_wins(batch) -> None:
    task = _task(batch, TaskType.FLOW_REACHABILITY)
    text = "FINAL ANSWER: YES\nOn reflection I was wrong.\nFINAL ANSWER: NO"
    assert extract_answer(task, text).value == "NO"


def test_bold_and_punctuated_markers(batch) -> None:
    task = _task(batch, TaskType.FLOW_REACHABILITY)
    assert extract_answer(task, "**FINAL ANSWER:** YES.").value == "YES"
    assert extract_answer(task, "Final Answer - no").value == "NO"


def test_integer_marker_beats_earlier_numbers(batch) -> None:
    task = _task(batch, TaskType.CONDITIONAL_COUNTING)
    text = "I see 2 valves first, then 4 pipes, then 3 valves.\nFINAL ANSWER: 3"
    assert extract_answer(task, text).value == "3"


def test_integer_fallback_count(batch) -> None:
    task = _task(batch, TaskType.CONDITIONAL_COUNTING)
    text = "Counting the incident green valves, the answer is 3."
    extracted = extract_answer(task, text)
    assert extracted.parser == "fallback_token"
    assert extracted.value == "3"


def test_valve_and_sensor_extraction(batch) -> None:
    valve_task = _task(batch, TaskType.FAULT_ISOLATION)
    sensor_task = _task(batch, TaskType.COMPLIANCE_CHECK)
    assert extract_answer(valve_task, "FINAL ANSWER: v-04").value.startswith("V-")
    assert extract_answer(sensor_task, "FINAL ANSWER: s-02").value.startswith("S-")


def test_missing_marker_is_a_format_failure(batch) -> None:
    task = _task(batch, TaskType.FLOW_REACHABILITY)
    outcome = grade_response(task, "I cannot determine this without more data.")
    assert outcome.correct is False
    assert outcome.extracted.value is None
    assert outcome.error_type == "answer_format_failure"


def test_wrong_answer_gets_type_specific_error(batch) -> None:
    boolean_task = _task(batch, TaskType.FLOW_REACHABILITY)
    wrong = "NO" if boolean_task.ground_truth.value else "YES"
    outcome = grade_response(boolean_task, f"FINAL ANSWER: {wrong}")
    assert outcome.correct is False
    assert outcome.error_type == "path_tracing_error"

    counting_task = _task(batch, TaskType.CONDITIONAL_COUNTING)
    gold = int(counting_task.ground_truth.value)
    outcome = grade_response(counting_task, f"FINAL ANSWER: {gold + 1}")
    assert outcome.correct is False
    assert outcome.error_type == "off_by_one_count"


def test_grader_uses_recomputed_truth_not_stored_answer(batch) -> None:
    task = _task(batch, TaskType.FLOW_REACHABILITY)
    tampered = task.model_copy(
        update={"ground_truth": GroundTruth.boolean(not bool(task.ground_truth.value))}
    )
    text = f"FINAL ANSWER: {'YES' if task.ground_truth.value else 'NO'}"
    outcome = grade_response(tampered, text)
    assert outcome.correct is True
    assert outcome.expected is not None
    assert outcome.expected.display == ("YES" if task.ground_truth.value else "NO")


def test_prompts_differ_by_mode_and_request_marker(batch) -> None:
    task = _task(batch, TaskType.FAULT_ISOLATION)
    vision = build_prompt(task, EvaluationMode.VISION)
    blind = build_prompt(task, EvaluationMode.BLIND)
    assert "green bow-tie" in vision
    assert task.question in vision
    assert "FINAL ANSWER:" in vision
    assert "do NOT have access" in blind
    assert "FINAL ANSWER:" in blind
    assert vision != blind


def test_extraction_uses_answer_kind(batch) -> None:
    task = _task(batch, TaskType.CONDITIONAL_COUNTING)
    assert task.ground_truth.kind is AnswerKind.INTEGER
    extracted = extract_answer(task, "FINAL ANSWER: 12")
    assert extracted.value == "12"


def test_solve_task_matches_every_ground_truth(batch) -> None:
    for task in batch.tasks:
        recomputed = solve_task(task)
        assert recomputed is not None
        assert recomputed.kind is task.ground_truth.kind
        assert recomputed.display == task.ground_truth.display
