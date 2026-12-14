from __future__ import annotations

import json
import math
from typing import Any

from app.evaluators.base import Evaluation

SUPPORTED_TYPES = {"string", "number", "integer", "boolean", "null"}


def _validate_flat_schema(value: Any, schema: dict[str, Any]) -> tuple[bool, str | None]:
    if schema.get("type") != "object":
        return False, "Only flat object schemas are supported"
    properties = schema.get("properties")
    required = schema.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list):
        return False, "Schema requires object properties and a required list"
    if set(properties) - set(required):
        return False, "Optional properties are not supported by the starter evaluator"
    for name, field_schema in properties.items():
        if not isinstance(field_schema, dict) or field_schema.get("type") not in SUPPORTED_TYPES:
            return False, f"Unsupported schema type for field '{name}'"
    if not isinstance(value, dict):
        return True, "Output is not a JSON object"
    if schema.get("additionalProperties") is False and set(value) - set(properties):
        return True, "Output contains additional properties"
    for name in required:
        if name not in value:
            return True, f"Output is missing required field '{name}'"
        expected = properties[name]["type"]
        actual = value[name]
        valid = (
            isinstance(actual, str)
            if expected == "string"
            else isinstance(actual, bool)
            if expected == "boolean"
            else actual is None
            if expected == "null"
            else isinstance(actual, int) and not isinstance(actual, bool)
            if expected == "integer"
            else isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and math.isfinite(actual)
            if expected == "number"
            else True
        )
        if not valid:
            return True, f"Field '{name}' has the wrong type"
    return True, None


def evaluate_json_output(
    *,
    invocation_id: str,
    model_id: str,
    output: str,
    schema: dict[str, Any] | None,
    reference_answer: dict[str, Any] | None = None,
) -> Evaluation:
    if schema is None:
        return Evaluation(
            invocation_id=invocation_id,
            model_id=model_id,
            error="No reference schema supplied",
            details={"reference_available": False},
        )
    try:
        parsed = json.loads(
            output,
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
        )
    except (json.JSONDecodeError, ValueError):
        return Evaluation(
            invocation_id=invocation_id,
            model_id=model_id,
            error="Invalid JSON",
            scores={
                "json_parse": 0,
                "schema_valid": 0,
                **(
                    {"reference_fields_correct": 0, "reference_field_accuracy_percent": 0}
                    if reference_answer is not None
                    else {}
                ),
            },
            details={"reference_available": reference_answer is not None},
        )

    schema_supported, schema_error = _validate_flat_schema(parsed, schema)
    if not schema_supported:
        return Evaluation(
            invocation_id=invocation_id,
            model_id=model_id,
            error=schema_error,
            details={"reference_available": reference_answer is not None},
        )

    schema_valid = schema_error is None
    details: dict[str, Any] = {
        "reference_available": reference_answer is not None,
        "schema_supported": True,
        "required_fields": len(schema.get("required", [])),
        "required_fields_present": sum(
            isinstance(parsed, dict) and key in parsed for key in schema.get("required", [])
        ),
        "extra_fields": sorted(set(parsed) - set(schema.get("properties", {})))
        if isinstance(parsed, dict)
        else [],
    }
    scores: dict[str, int] = {"json_parse": 1, "schema_valid": int(schema_valid)}
    if reference_answer is not None:
        expected = len(reference_answer)
        correct = (
            sum(parsed.get(key) == value for key, value in reference_answer.items())
            if isinstance(parsed, dict)
            else 0
        )
        scores["reference_fields_correct"] = correct
        scores["reference_field_accuracy_percent"] = (
            round(correct * 100 / expected) if expected else 0
        )
        details["reference_fields"] = {
            key: {
                "expected": value,
                "actual": parsed.get(key) if isinstance(parsed, dict) else None,
                "correct": isinstance(parsed, dict) and parsed.get(key) == value,
            }
            for key, value in reference_answer.items()
        }
    return Evaluation(
        invocation_id=invocation_id,
        model_id=model_id,
        scores=scores,
        error=None if schema_valid else schema_error,
        details=details,
    )
