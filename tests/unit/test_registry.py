from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from app.registry.loader import load_registry


def _write_configs(
    tmp_path: Path,
    *,
    providers: dict | None = None,  # type: ignore[type-arg]
    models: dict | None = None,  # type: ignore[type-arg]
    usecases: dict | None = None,  # type: ignore[type-arg]
    evaluators: dict | None = None,  # type: ignore[type-arg]
) -> Path:
    defaults_providers = {"providers": [{"id": "fake", "type": "fake"}]}
    defaults_models = {
        "models": [
            {
                "id": "fake-fast",
                "provider": "fake",
                "upstream_model": "fake-fast",
                "display_name": "Fake Fast",
            }
        ]
    }

    for name, data in [
        ("providers.yaml", providers or defaults_providers),
        ("models.yaml", models or defaults_models),
        ("usecases.yaml", usecases or {"usecases": []}),
        ("evaluators.yaml", evaluators or {"evaluators": []}),
    ]:
        (tmp_path / name).write_text(yaml.dump(data))

    return tmp_path


def test_load_valid_config(tmp_path: Path) -> None:
    cfg = _write_configs(tmp_path)
    reg = load_registry(cfg)
    assert "fake-fast" in reg.models
    assert "fake" in reg.providers


def test_model_unknown_provider(tmp_path: Path) -> None:
    cfg = _write_configs(
        tmp_path,
        models={
            "models": [
                {
                    "id": "bad",
                    "provider": "nonexistent",
                    "upstream_model": "x",
                    "display_name": "Bad",
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="unknown provider"):
        load_registry(cfg)


def test_model_missing_field(tmp_path: Path) -> None:
    cfg = _write_configs(
        tmp_path,
        models={"models": [{"id": "bad"}]},
    )
    with pytest.raises((ValueError, TypeError, KeyError)):
        load_registry(cfg)


def test_usecase_unknown_evaluator(tmp_path: Path) -> None:
    cfg = _write_configs(
        tmp_path,
        usecases={
            "usecases": [
                {
                    "id": "bad-usecase",
                    "label": "Bad",
                    "default_evaluator_id": "nonexistent",
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="unknown evaluator"):
        load_registry(cfg)


def test_api_key_disables_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DO_MODEL_ACCESS_KEY", raising=False)
    cfg = _write_configs(
        tmp_path,
        providers={
            "providers": [
                {
                    "id": "needs-key",
                    "type": "openai_compat",
                    "base_url": "https://example.com",
                    "api_key_env": "DO_MODEL_ACCESS_KEY",
                }
            ]
        },
        models={
            "models": [
                {
                    "id": "gated",
                    "provider": "needs-key",
                    "upstream_model": "x",
                    "display_name": "Gated",
                }
            ]
        },
    )
    reg = load_registry(cfg)
    assert reg.models["gated"].enabled is False
    assert len(reg.enabled_models()) == 0
