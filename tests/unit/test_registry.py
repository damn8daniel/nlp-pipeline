"""Tests for the model registry."""

from pathlib import Path

import torch
import torch.nn as nn

from nlp_pipeline.registry.model_registry import ModelRegistry


class _DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 2)


class TestModelRegistry:
    def test_register_and_list(self, tmp_path: Path):
        reg = ModelRegistry(tmp_path / "registry")
        model = _DummyModel()

        meta = reg.register(model, "test_model", metrics={"accuracy": 0.95})
        assert meta.version == 1
        assert meta.name == "test_model"

        assert reg.list_models() == ["test_model"]
        assert reg.list_versions("test_model") == [1]

    def test_multiple_versions(self, tmp_path: Path):
        reg = ModelRegistry(tmp_path / "registry")
        model = _DummyModel()

        reg.register(model, "my_model")
        reg.register(model, "my_model")
        reg.register(model, "my_model")

        assert reg.list_versions("my_model") == [1, 2, 3]

    def test_load_restores_weights(self, tmp_path: Path):
        reg = ModelRegistry(tmp_path / "registry")
        model = _DummyModel()
        # Set known weights.
        with torch.no_grad():
            model.linear.weight.fill_(42.0)

        reg.register(model, "w_model")

        model2 = _DummyModel()
        reg.load(model2, "w_model", version=1)
        assert torch.allclose(model2.linear.weight, torch.tensor(42.0))

    def test_deploy_and_get(self, tmp_path: Path):
        reg = ModelRegistry(tmp_path / "registry")
        model = _DummyModel()
        reg.register(model, "deploy_test")

        slot = reg.deploy("deploy_test", version=1, slot="production")
        assert slot.slot == "production"
        assert slot.version == 1

        loaded = reg.get_deployment("production")
        assert loaded is not None
        assert loaded.model_name == "deploy_test"

    def test_ab_deployment(self, tmp_path: Path):
        reg = ModelRegistry(tmp_path / "registry")
        model = _DummyModel()
        reg.register(model, "ab_model")
        reg.register(model, "ab_model")

        reg.deploy("ab_model", 1, slot="production", traffic_pct=80.0)
        reg.deploy("ab_model", 2, slot="canary", traffic_pct=20.0)

        deployments = reg.list_deployments()
        assert len(deployments) == 2
        total_traffic = sum(d.traffic_pct for d in deployments)
        assert total_traffic == 100.0

    def test_delete_version(self, tmp_path: Path):
        reg = ModelRegistry(tmp_path / "registry")
        model = _DummyModel()
        reg.register(model, "del_model")
        assert reg.list_versions("del_model") == [1]
        reg.delete_version("del_model", 1)
        assert reg.list_versions("del_model") == []
