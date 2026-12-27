"""Tests for the SDK configuration merge and coercion helpers."""

from __future__ import annotations

import pytest

from src.core.config import _coerce_value, _deep_merge
from src.core.types import BackboneType, DeviceType, SelectionPolicyType


class TestDeepMerge:
    """Tests for the _deep_merge(base, override) helper."""

    def test_nested_override(self) -> None:
        """Override values in nested dicts are applied recursively."""
        base = {"a": {"b": 1, "c": 2}, "d": 3}
        override = {"a": {"b": 10}}
        result = _deep_merge(base, override)
        assert result == {"a": {"b": 10, "c": 2}, "d": 3}

    def test_scalar_override_replaces(self) -> None:
        """A scalar override replaces the scalar in base."""
        base = {"key": "old"}
        override = {"key": "new"}
        result = _deep_merge(base, override)
        assert result["key"] == "new"

    def test_new_keys_added(self) -> None:
        """Non-overlapping keys from override are added to the result."""
        base = {"x": 1}
        override = {"y": 2}
        result = _deep_merge(base, override)
        assert result == {"x": 1, "y": 2}

    def test_does_not_mutate_base(self) -> None:
        """The original base dict is not modified."""
        base = {"a": {"b": 1}}
        override = {"a": {"b": 2}}
        _deep_merge(base, override)
        assert base["a"]["b"] == 1

    def test_does_not_mutate_override(self) -> None:
        """The original override dict is not modified."""
        base = {"a": 1}
        override = {"a": {"nested": [1, 2]}}
        result = _deep_merge(base, override)
        # Mutating the result should not affect the override
        result["a"]["nested"].append(3)
        assert override["a"]["nested"] == [1, 2]

    def test_empty_override(self) -> None:
        """An empty override returns a copy of the base."""
        base = {"a": {"b": 1}, "c": 3}
        result = _deep_merge(base, {})
        assert result == base
        assert result is not base

    def test_empty_base(self) -> None:
        """An empty base returns a copy of the override."""
        override = {"a": 1, "b": {"c": 2}}
        result = _deep_merge({}, override)
        assert result == override
        assert result is not override

    def test_both_empty(self) -> None:
        """Merging two empty dicts yields an empty dict."""
        result = _deep_merge({}, {})
        assert result == {}

    def test_list_replacement(self) -> None:
        """Lists in override replace lists in base (no element-level merge)."""
        base = {"items": [1, 2, 3]}
        override = {"items": [4, 5]}
        result = _deep_merge(base, override)
        assert result == {"items": [4, 5]}

    def test_scalar_replaces_dict(self) -> None:
        """A scalar override replaces an entire nested dict."""
        base = {"a": {"b": 1, "c": 2}}
        override = {"a": "flat_value"}
        result = _deep_merge(base, override)
        assert result == {"a": "flat_value"}

    def test_dict_replaces_scalar(self) -> None:
        """A dict override replaces a scalar in base."""
        base = {"a": "flat_value"}
        override = {"a": {"b": 1}}
        result = _deep_merge(base, override)
        assert result == {"a": {"b": 1}}

    def test_deeply_nested(self) -> None:
        """Deep nesting (3+ levels) merges correctly."""
        base = {"l1": {"l2": {"l3": {"val": 1, "keep": True}}}}
        override = {"l1": {"l2": {"l3": {"val": 99}}}}
        result = _deep_merge(base, override)
        assert result["l1"]["l2"]["l3"]["val"] == 99
        assert result["l1"]["l2"]["l3"]["keep"] is True

    def test_multiple_new_keys_at_different_levels(self) -> None:
        """New keys are added at every level of nesting."""
        base = {"a": {"x": 1}}
        override = {"a": {"y": 2}, "b": {"z": 3}}
        result = _deep_merge(base, override)
        assert result == {"a": {"x": 1, "y": 2}, "b": {"z": 3}}


# ============================================================================
# 2. Tests: _coerce_value
# ============================================================================


class TestCoerceValue:
    """Tests for the _coerce_value(current, raw) helper."""

    # -- bool ---------------------------------------------------------------

    @pytest.mark.parametrize("raw", ["true", "True", "TRUE", "1", "yes", "Yes"])
    def test_bool_truthy(self, raw: str) -> None:
        """Truthy string variants are coerced to True."""
        assert _coerce_value(True, raw) is True
        assert _coerce_value(False, raw) is True

    @pytest.mark.parametrize("raw", ["false", "False", "0", "no", "No", "random"])
    def test_bool_falsy(self, raw: str) -> None:
        """Non-truthy strings are coerced to False."""
        assert _coerce_value(True, raw) is False
        assert _coerce_value(False, raw) is False

    # -- int ----------------------------------------------------------------

    def test_int_coercion(self) -> None:
        """Numeric strings are coerced to int when current is int."""
        assert _coerce_value(0, "42") == 42
        assert isinstance(_coerce_value(0, "42"), int)

    def test_int_negative(self) -> None:
        """Negative numeric strings are coerced correctly."""
        assert _coerce_value(0, "-7") == -7

    def test_int_large(self) -> None:
        """Large integers are coerced correctly."""
        assert _coerce_value(0, "1000000") == 1_000_000

    def test_int_zero(self) -> None:
        """Zero is coerced correctly for int type."""
        assert _coerce_value(5, "0") == 0
        assert isinstance(_coerce_value(5, "0"), int)

    # -- float --------------------------------------------------------------

    def test_float_coercion(self) -> None:
        """Numeric strings are coerced to float when current is float."""
        result = _coerce_value(0.0, "3.14")
        assert result == pytest.approx(3.14)
        assert isinstance(result, float)

    def test_float_scientific(self) -> None:
        """Scientific notation strings are coerced to float."""
        result = _coerce_value(0.0, "1e-3")
        assert result == pytest.approx(0.001)

    def test_float_negative(self) -> None:
        """Negative float strings are coerced correctly."""
        result = _coerce_value(0.0, "-2.5")
        assert result == pytest.approx(-2.5)

    # -- str Enum -----------------------------------------------------------

    def test_device_type_enum(self) -> None:
        """A DeviceType str enum is coerced from its string value."""
        result = _coerce_value(DeviceType.auto, "cpu")
        assert result == DeviceType.cpu
        assert isinstance(result, DeviceType)

    def test_selection_policy_enum(self) -> None:
        """A SelectionPolicyType str enum is coerced from its string value."""
        result = _coerce_value(SelectionPolicyType.puct, "gumbel")
        assert result == SelectionPolicyType.gumbel

    def test_backbone_type_enum(self) -> None:
        """A BackboneType str enum is coerced from its string value."""
        result = _coerce_value(BackboneType.resnet, "transformer")
        assert result == BackboneType.transformer

    # -- plain str ----------------------------------------------------------

    def test_non_str_non_numeric_passthrough(self) -> None:
        """When current is not bool/int/float/str, raw is returned unchanged."""
        result = _coerce_value(None, "anything")
        assert result == "anything"

        result = _coerce_value([1, 2], "list_value")
        assert result == "list_value"

    def test_plain_str_passthrough(self) -> None:
        """When current is a plain str, raw is returned unchanged."""
        result = _coerce_value("hello", "world")
        assert result == "world"
        assert isinstance(result, str)

    def test_plain_str_empty(self) -> None:
        """An empty string is returned as-is when current is str."""
        result = _coerce_value("default", "")
        assert result == ""


# ============================================================================
# 3. Tests: MCTSConfig
# ============================================================================
