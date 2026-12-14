from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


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
    judge_only: bool = False


class UseCaseConfig(BaseModel):
    id: str
    label: str
    description: str = ""
    system_prompt: str = ""
    sample_prompt: str = ""
    default_params: dict[str, float | int | None] = {}
    default_evaluator_id: str | None = None
    dataset_id: str | None = None
    input_kind: str = "text"
    renderer_kind: str = "markdown"
    evaluator_ids: list[str] = Field(default_factory=list)
    criteria: list[str] = Field(default_factory=list)
    coming_soon: bool = False

    @field_validator("input_kind")
    @classmethod
    def validate_input_kind(cls, value: str) -> str:
        if value not in {"text", "source", "schema", "reference"}:
            raise ValueError(f"Unknown input kind: {value}")
        return value

    @field_validator("renderer_kind")
    @classmethod
    def validate_renderer_kind(cls, value: str) -> str:
        if value not in {"markdown", "json", "code"}:
            raise ValueError(f"Unknown renderer kind: {value}")
        return value


class DatasetExample(BaseModel):
    id: str
    usecase_id: str
    title: str
    prompt: str
    reference_answer: object | None = None
    json_schema: dict[str, object] | None = Field(default=None, alias="schema")
    metadata: dict[str, object] = Field(default_factory=dict)


class DatasetConfig(BaseModel):
    id: str
    version: str
    max_examples_per_usecase: int = Field(default=10, ge=1, le=10)
    examples: list[DatasetExample]

    @field_validator("examples")
    @classmethod
    def validate_unique_examples(cls, examples: list[DatasetExample]) -> list[DatasetExample]:
        ids = [example.id for example in examples]
        if len(ids) != len(set(ids)):
            raise ValueError("Dataset example IDs must be unique")
        return examples


class EvaluatorConfig(BaseModel):
    id: str
    type: str
    judge_model_id: str | None = None
    rubric_version: str | None = None
    rubric_text: str | None = None
    criteria: list[str] = Field(default_factory=list)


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
            if e.type not in ("llm_judge", "deterministic_json"):
                raise ValueError(f"Unknown evaluator type: {e.type}")
        return v
