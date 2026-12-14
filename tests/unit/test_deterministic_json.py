from __future__ import annotations

from app.evaluators.deterministic_json import evaluate_json_output

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"invoice_id": {"type": "string"}, "amount": {"type": "number"}},
    "required": ["invoice_id", "amount"],
}
REFERENCE = {"invoice_id": "INV-102", "amount": 1250}


def test_valid_json_schema_and_reference() -> None:
    result = evaluate_json_output(
        invocation_id="i1",
        model_id="m1",
        output='{"invoice_id":"INV-102","amount":1250}',
        schema=SCHEMA,
        reference_answer=REFERENCE,
    )
    assert result.error is None
    assert result.scores == {
        "json_parse": 1,
        "schema_valid": 1,
        "reference_fields_correct": 2,
        "reference_field_accuracy_percent": 100,
    }


def test_invalid_json_is_not_schema_failure() -> None:
    result = evaluate_json_output(
        invocation_id="i1",
        model_id="m1",
        output="not json",
        schema=SCHEMA,
        reference_answer=REFERENCE,
    )
    assert result.error == "Invalid JSON"
    assert result.scores["json_parse"] == 0
    assert result.scores["schema_valid"] == 0
    assert result.scores["reference_field_accuracy_percent"] == 0


def test_missing_and_wrong_reference_fields_count_incorrect() -> None:
    result = evaluate_json_output(
        invocation_id="i1",
        model_id="m1",
        output='{"invoice_id":"wrong"}',
        schema=SCHEMA,
        reference_answer=REFERENCE,
    )
    assert result.error is not None
    assert result.scores["schema_valid"] == 0
    assert result.scores["reference_fields_correct"] == 0


def test_no_reference_is_not_scored() -> None:
    result = evaluate_json_output(
        invocation_id="i1",
        model_id="m1",
        output='{"invoice_id":"INV-102","amount":1250}',
        schema=SCHEMA,
    )
    assert "reference_fields_correct" not in result.scores
