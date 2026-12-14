from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.registry.models import (
    DatasetConfig,
    EvaluatorConfig,
    EvaluatorsFile,
    ModelConfig,
    ModelsFile,
    ProviderConfig,
    ProvidersFile,
    UseCaseConfig,
    UseCasesFile,
)


@dataclass
class Registry:
    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    models: dict[str, ModelConfig] = field(default_factory=dict)
    usecases: dict[str, UseCaseConfig] = field(default_factory=dict)
    evaluators: dict[str, EvaluatorConfig] = field(default_factory=dict)
    datasets: dict[str, DatasetConfig] = field(default_factory=dict)

    def enabled_models(self) -> dict[str, ModelConfig]:
        return {k: v for k, v in self.models.items() if v.enabled}


def _load_yaml(path: Path) -> dict:  # type: ignore[type-arg]
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_registry(
    config_dir: Path,
    api_keys: dict[str, str | None] | None = None,
) -> Registry:
    providers_data = _load_yaml(config_dir / "providers.yaml")
    pf = ProvidersFile(**providers_data)
    providers = {p.id: p for p in pf.providers}

    models_data = _load_yaml(config_dir / "models.yaml")
    mf = ModelsFile(**models_data)

    for m in mf.models:
        if m.provider not in providers:
            raise ValueError(f"Model '{m.id}' references unknown provider '{m.provider}'")
        prov = providers[m.provider]
        if prov.api_key_env:
            if api_keys is not None:
                key_present = bool(api_keys.get(prov.api_key_env))
            else:
                key_present = bool(os.environ.get(prov.api_key_env))
            if not key_present:
                m.enabled = False

    models = {m.id: m for m in mf.models}

    usecases_data = _load_yaml(config_dir / "usecases.yaml")
    ucf = UseCasesFile(**usecases_data)
    usecases = {uc.id: uc for uc in ucf.usecases}

    evals_data = _load_yaml(config_dir / "evaluators.yaml")
    ef = EvaluatorsFile(**evals_data)

    eval_ids = {e.id for e in ef.evaluators}
    for uc in ucf.usecases:
        if uc.default_evaluator_id is not None and uc.default_evaluator_id not in eval_ids:
            raise ValueError(
                f"Use case '{uc.id}' references unknown evaluator '{uc.default_evaluator_id}'"
            )

    evaluators = {e.id: e for e in ef.evaluators}

    datasets: dict[str, DatasetConfig] = {}
    datasets_dir = config_dir / "datasets"
    if datasets_dir.exists():
        for path in sorted(datasets_dir.glob("*.yaml")):
            dataset = DatasetConfig(**_load_yaml(path))
            if dataset.id in datasets:
                raise ValueError(f"Duplicate dataset ID '{dataset.id}'")
            if any(example.usecase_id not in usecases for example in dataset.examples):
                raise ValueError(f"Dataset '{dataset.id}' references an unknown use case")
            datasets[dataset.id] = dataset

    for uc in ucf.usecases:
        if uc.dataset_id is not None and uc.dataset_id not in datasets:
            raise ValueError(f"Use case '{uc.id}' references unknown dataset '{uc.dataset_id}'")
        for evaluator_id in uc.evaluator_ids:
            if evaluator_id not in eval_ids:
                raise ValueError(
                    f"Use case '{uc.id}' references unknown evaluator '{evaluator_id}'"
                )

    return Registry(
        providers=providers,
        models=models,
        usecases=usecases,
        evaluators=evaluators,
        datasets=datasets,
    )
