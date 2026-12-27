"""A stand-in for torch, so the network modules can be tested without real tensors."""

from __future__ import annotations

from unittest.mock import MagicMock

# ============================================================================
# Mock torch infrastructure
# ============================================================================


class MockModule:
    """Minimal stand-in for ``torch.nn.Module``.

    Supports subclassing and the ``super().__init__()`` call pattern used
    by all network classes.  Implements ``__call__`` to delegate to ``forward``
    just like the real ``nn.Module``.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __call__(self, *args: object, **kwargs: object) -> object:
        """Delegate to forward(), mirroring nn.Module.__call__."""
        return self.forward(*args, **kwargs)  # type: ignore[attr-defined]

    def eval(self) -> MockModule:
        return self


class _NoGrad:
    """Mock for ``torch.no_grad`` that works as both context manager and decorator."""

    def __enter__(self) -> _NoGrad:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def __call__(self, func):  # type: ignore[no-untyped-def]
        """When used as a decorator, pass the function through unchanged."""
        return func


def build_mock_torch() -> tuple[MagicMock, MagicMock, MagicMock]:
    """Construct mock torch, torch.nn, and torch.nn.functional modules."""
    mt = MagicMock()
    mn = MagicMock()
    mf = MagicMock()

    # nn.Module must be a real class so subclassing works
    mn.Module = MockModule

    # torch.no_grad must work as @torch.no_grad() decorator
    mt.no_grad = _NoGrad

    # Tensor as a real type for annotation compatibility
    mt.Tensor = type("Tensor", (), {})

    # Wire up hierarchy
    mt.nn = mn
    mn.functional = mf

    return mt, mn, mf
