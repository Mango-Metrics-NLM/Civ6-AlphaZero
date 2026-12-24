"""Tests for the learner's fallback evaluation function."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.training.learner import _dummy_eval_fn


class TestDummyEvalFn:
    """Tests for the module-level _dummy_eval_fn."""

    def test_uniform_policy_over_valid_actions(self) -> None:
        """Returns uniform distribution over valid (masked) actions."""
        spatial = np.zeros((6, 8, 8), dtype=np.float32)
        vector = np.zeros(4, dtype=np.float32)
        action_mask = np.array([True, True, True, False, False], dtype=np.bool_)

        policy, _value = _dummy_eval_fn(spatial, vector, action_mask)

        # 3 valid actions -> each gets 1/3
        expected_policy = np.array([1 / 3, 1 / 3, 1 / 3, 0.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(policy, expected_policy, atol=1e-6)

    def test_value_is_zero(self) -> None:
        """Always returns value 0.0."""
        spatial = np.zeros((6, 8, 8), dtype=np.float32)
        vector = np.zeros(4, dtype=np.float32)
        action_mask = np.ones(5, dtype=np.bool_)

        _, value = _dummy_eval_fn(spatial, vector, action_mask)
        assert value == 0.0

    def test_all_valid_actions(self) -> None:
        """When all actions are valid, uniform distribution over all."""
        spatial = np.zeros((2, 4, 4), dtype=np.float32)
        vector = np.zeros(3, dtype=np.float32)
        action_mask = np.ones(4, dtype=np.bool_)

        policy, value = _dummy_eval_fn(spatial, vector, action_mask)

        expected = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        np.testing.assert_allclose(policy, expected, atol=1e-6)
        assert value == 0.0

    def test_single_valid_action(self) -> None:
        """When only one action is valid, it gets probability 1.0."""
        spatial = np.zeros((2, 4, 4), dtype=np.float32)
        vector = np.zeros(3, dtype=np.float32)
        action_mask = np.array([False, False, True, False], dtype=np.bool_)

        policy, _ = _dummy_eval_fn(spatial, vector, action_mask)

        expected = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(policy, expected, atol=1e-6)

    def test_no_valid_actions_fallback(self) -> None:
        """When no actions are valid, falls back to uniform over all actions."""
        spatial = np.zeros((2, 4, 4), dtype=np.float32)
        vector = np.zeros(3, dtype=np.float32)
        action_mask = np.array([False, False, False, False], dtype=np.bool_)

        policy, value = _dummy_eval_fn(spatial, vector, action_mask)

        # Fallback: uniform over all 4 actions
        expected = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        np.testing.assert_allclose(policy, expected, atol=1e-6)
        assert value == 0.0

    def test_policy_sums_to_one(self) -> None:
        """Policy output always sums to 1.0 (is a valid distribution)."""
        spatial = np.zeros((6, 8, 8), dtype=np.float32)
        vector = np.zeros(4, dtype=np.float32)

        # Test several mask configurations
        masks = [
            np.array([True, True, True, True, True], dtype=np.bool_),
            np.array([True, False, False, False, False], dtype=np.bool_),
            np.array([True, True, False, True, False], dtype=np.bool_),
            np.array([False, False, False, False, False], dtype=np.bool_),
        ]

        for mask in masks:
            policy, _ = _dummy_eval_fn(spatial, vector, mask)
            assert pytest.approx(policy.sum(), abs=1e-6) == 1.0

    def test_policy_shape_matches_action_mask(self) -> None:
        """Output policy shape matches the action_mask shape."""
        spatial = np.zeros((2, 4, 4), dtype=np.float32)
        vector = np.zeros(3, dtype=np.float32)

        for action_size in [3, 5, 10, 100]:
            action_mask = np.ones(action_size, dtype=np.bool_)
            policy, _ = _dummy_eval_fn(spatial, vector, action_mask)
            assert policy.shape == (action_size,)

    def test_invalid_actions_get_zero_probability(self) -> None:
        """Actions masked as invalid should have zero probability."""
        spatial = np.zeros((2, 4, 4), dtype=np.float32)
        vector = np.zeros(3, dtype=np.float32)
        action_mask = np.array([True, False, True, False, True], dtype=np.bool_)

        policy, _ = _dummy_eval_fn(spatial, vector, action_mask)

        # Invalid actions (indices 1 and 3) should be 0.0
        assert policy[1] == 0.0
        assert policy[3] == 0.0
        # Valid actions (indices 0, 2, 4) should each be 1/3
        np.testing.assert_allclose(policy[0], 1.0 / 3, atol=1e-6)
        np.testing.assert_allclose(policy[2], 1.0 / 3, atol=1e-6)
        np.testing.assert_allclose(policy[4], 1.0 / 3, atol=1e-6)


# ===================================================================
# update_learning_rate tests
# ===================================================================
