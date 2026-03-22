"""Versioned model registry with A/B deployment support.

Models are stored as:

    <registry_root>/<model_name>/v<version>/
        model.pt          — serialized state_dict
        metadata.json     — training metrics, timestamp, config

Deployment slots (``production``, ``shadow``, ``canary``) point at a
specific version.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


@dataclass
class ModelMetadata:
    name: str
    version: int
    created_at: float = field(default_factory=time.time)
    metrics: dict[str, float] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


@dataclass
class DeploymentSlot:
    """Maps a slot name to a model version."""
    slot: str  # e.g. "production", "shadow", "canary"
    model_name: str
    version: int
    traffic_pct: float = 100.0  # percentage of traffic


class ModelRegistry:
    """File-system-backed model registry."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Model versioning
    # ------------------------------------------------------------------

    def _model_dir(self, name: str) -> Path:
        return self.root / name

    def _version_dir(self, name: str, version: int) -> Path:
        return self._model_dir(name) / f"v{version}"

    def list_models(self) -> list[str]:
        return sorted(d.name for d in self.root.iterdir() if d.is_dir() and d.name != "_deployments")

    def list_versions(self, name: str) -> list[int]:
        d = self._model_dir(name)
        if not d.exists():
            return []
        return sorted(
            int(p.name[1:])
            for p in d.iterdir()
            if p.is_dir() and p.name.startswith("v")
        )

    def next_version(self, name: str) -> int:
        versions = self.list_versions(name)
        return (versions[-1] + 1) if versions else 1

    def register(
        self,
        model: nn.Module,
        name: str,
        metrics: dict[str, float] | None = None,
        config: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> ModelMetadata:
        """Save a new version of *model* under *name*."""
        version = self.next_version(name)
        vdir = self._version_dir(name, version)
        vdir.mkdir(parents=True, exist_ok=True)

        torch.save(model.state_dict(), vdir / "model.pt")

        meta = ModelMetadata(
            name=name,
            version=version,
            metrics=metrics or {},
            config=config or {},
            tags=tags or [],
        )
        (vdir / "metadata.json").write_text(json.dumps(asdict(meta), indent=2))
        return meta

    def load(self, model: nn.Module, name: str, version: int) -> ModelMetadata:
        """Load a specific version's state_dict into *model*."""
        vdir = self._version_dir(name, version)
        if not vdir.exists():
            raise FileNotFoundError(f"No version {version} for model '{name}'")
        state = torch.load(vdir / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        meta_raw = json.loads((vdir / "metadata.json").read_text())
        return ModelMetadata(**meta_raw)

    def get_metadata(self, name: str, version: int) -> ModelMetadata:
        vdir = self._version_dir(name, version)
        meta_raw = json.loads((vdir / "metadata.json").read_text())
        return ModelMetadata(**meta_raw)

    def delete_version(self, name: str, version: int) -> None:
        vdir = self._version_dir(name, version)
        if vdir.exists():
            shutil.rmtree(vdir)

    # ------------------------------------------------------------------
    # A/B deployment
    # ------------------------------------------------------------------

    @property
    def _deploy_dir(self) -> Path:
        d = self.root / "_deployments"
        d.mkdir(exist_ok=True)
        return d

    def deploy(
        self,
        model_name: str,
        version: int,
        slot: str = "production",
        traffic_pct: float = 100.0,
    ) -> DeploymentSlot:
        """Assign *model_name*:v*version* to the given deployment slot."""
        vdir = self._version_dir(model_name, version)
        if not vdir.exists():
            raise FileNotFoundError(f"{model_name} v{version} not found")

        ds = DeploymentSlot(
            slot=slot,
            model_name=model_name,
            version=version,
            traffic_pct=traffic_pct,
        )
        path = self._deploy_dir / f"{slot}.json"
        path.write_text(json.dumps(asdict(ds), indent=2))
        return ds

    def get_deployment(self, slot: str = "production") -> DeploymentSlot | None:
        path = self._deploy_dir / f"{slot}.json"
        if not path.exists():
            return None
        raw = json.loads(path.read_text())
        return DeploymentSlot(**raw)

    def list_deployments(self) -> list[DeploymentSlot]:
        slots: list[DeploymentSlot] = []
        for p in sorted(self._deploy_dir.glob("*.json")):
            raw = json.loads(p.read_text())
            slots.append(DeploymentSlot(**raw))
        return slots

    def undeploy(self, slot: str) -> None:
        path = self._deploy_dir / f"{slot}.json"
        if path.exists():
            path.unlink()

    def resolve_ab(
        self, slots: list[str] | None = None
    ) -> list[DeploymentSlot]:
        """Return active deployment slots, useful for implementing A/B routing."""
        if slots is None:
            return self.list_deployments()
        result = []
        for s in slots:
            dep = self.get_deployment(s)
            if dep is not None:
                result.append(dep)
        return result
