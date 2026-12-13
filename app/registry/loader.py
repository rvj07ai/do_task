from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.registry.models import (
    EvaluatorConfig,
    EvaluatorsFile,
    ModelConfig,
    ModelsFile,
    PresetConfig,
    PresetsFile,
    ProviderConfig,
    ProvidersFile,
)


@dataclass
class Registry:
    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    models: dict[str, ModelConfig] = field(default_factory=dict)
    presets: dict[str, PresetConfig] = field(default_factory=dict)
    evaluators: dict[str, EvaluatorConfig] = field(default_factory=dict)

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

    presets_data = _load_yaml(config_dir / "presets.yaml")
    presf = PresetsFile(**presets_data)
    presets = {p.id: p for p in presf.presets}

    evals_data = _load_yaml(config_dir / "evaluators.yaml")
    ef = EvaluatorsFile(**evals_data)

    eval_ids = {e.id for e in ef.evaluators}
    for preset in presf.presets:
        if preset.default_evaluator_id is not None and preset.default_evaluator_id not in eval_ids:
            raise ValueError(
                f"Preset '{preset.id}' references unknown evaluator "
                f"'{preset.default_evaluator_id}'"
            )

    evaluators = {e.id: e for e in ef.evaluators}

    return Registry(
        providers=providers,
        models=models,
        presets=presets,
        evaluators=evaluators,
    )
