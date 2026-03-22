"""Shared fixtures for tests."""

import pytest
import torch


@pytest.fixture(autouse=True)
def _reproducible():
    """Set seeds for reproducibility in tests."""
    torch.manual_seed(42)
    yield
