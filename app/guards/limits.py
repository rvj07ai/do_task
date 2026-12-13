"""Input validation guards."""

from __future__ import annotations


def check_input_length(text: str, max_chars: int) -> str | None:
    """Return an error message if text exceeds max_chars, else None."""
    if len(text) > max_chars:
        return f"Input exceeds maximum of {max_chars} characters"
    return None


def check_model_count(count: int, max_models: int) -> str | None:
    """Return an error message if count exceeds max_models, else None."""
    if count > max_models:
        return f"Max {max_models} models allowed"
    return None
