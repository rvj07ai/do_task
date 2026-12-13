from __future__ import annotations

from pydantic import BaseModel, field_validator


class ProviderConfig(BaseModel):
    id: str
    type: str
    base_url: str | None = None
    api_key_env: str | None = None
    max_concurrency: int = 8


class ModelConfig(BaseModel):
    id: str
    provider: str
    upstream_model: str
    display_name: str
    context_window: int | None = None
    input_price_per_m: float | None = None
    output_price_per_m: float | None = None
    params: list[str] = ["temperature", "top_p", "max_tokens"]
    enabled: bool = True
    default: bool = False


class UseCaseConfig(BaseModel):
    id: str
    label: str
    system_prompt: str = ""
    sample_prompt: str = ""
    default_params: dict[str, float | int | None] = {}
    default_evaluator_id: str | None = None


class EvaluatorConfig(BaseModel):
    id: str
    type: str
    judge_model_id: str | None = None
    rubric_version: str | None = None
    rubric_text: str | None = None


class ProvidersFile(BaseModel):
    providers: list[ProviderConfig]


class ModelsFile(BaseModel):
    models: list[ModelConfig]


class UseCasesFile(BaseModel):
    usecases: list[UseCaseConfig] = []


class EvaluatorsFile(BaseModel):
    evaluators: list[EvaluatorConfig] = []

    @field_validator("evaluators")
    @classmethod
    def validate_evaluator_types(cls, v: list[EvaluatorConfig]) -> list[EvaluatorConfig]:
        for e in v:
            if e.type not in ("llm_judge",):
                raise ValueError(f"Unknown evaluator type: {e.type}")
        return v
