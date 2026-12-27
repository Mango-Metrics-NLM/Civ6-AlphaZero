"""``src.core.networks`` imports with and without torch, and leaves torch alone."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType
from unittest.mock import patch

from tests.unit.core.networks.torch_mock import build_mock_torch

_mock_torch, _mock_nn, _mock_nn_functional = build_mock_torch()


def _import_networks_with(torch_module: object) -> ModuleType:
    """Import ``src.core.networks`` afresh with ``torch_module`` in place of torch.

    None makes ``import torch`` raise ModuleNotFoundError. Every change to
    ``sys.modules`` is undone, so later tests still get the real torch.
    """
    with patch.dict(sys.modules):
        for key in [k for k in sys.modules if k.startswith("src.core.networks")]:
            del sys.modules[key]
        sys.modules["torch"] = torch_module  # type: ignore[assignment]
        if torch_module is not None:
            sys.modules["torch.nn"] = _mock_nn
            sys.modules["torch.nn.functional"] = _mock_nn_functional
        return importlib.import_module("src.core.networks")


class TestHasTorchGuard:
    """Verify the conditional export logic in src.core.networks.__init__."""

    def test_only_has_torch_exported_when_missing(self) -> None:
        """HAS_TORCH is False and nothing else is exported without torch."""
        mod = _import_networks_with(None)
        assert mod.HAS_TORCH is False
        assert mod.__all__ == ["HAS_TORCH"]

    def test_has_torch_true_when_torch_available(self) -> None:
        """HAS_TORCH is True and full exports present when torch is importable."""
        mod = _import_networks_with(_mock_torch)
        assert mod.HAS_TORCH is True
        assert set(mod.__all__) == {
            "HAS_TORCH",
            "DualHeadNetwork",
            "PolicyHead",
            "ValueHead",
            "build_network",
            "compute_combined_loss",
            "compute_policy_loss",
            "compute_value_loss",
        }

    def test_torch_is_left_as_it_was(self) -> None:
        """The mock does not leak into the rest of the test session."""
        before = sys.modules.get("torch")
        _import_networks_with(_mock_torch)
        assert sys.modules.get("torch") is before
        assert before is not _mock_torch
