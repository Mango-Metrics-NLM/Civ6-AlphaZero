"""Tests for the PUCT selection policy."""

from __future__ import annotations

import numpy as np

from src.core.mcts.policies import PUCTPolicy
from src.core.types import DEFAULT_C_PUCT


class TestPUCTPolicy:
    """Tests for the PUCT child selection policy."""

    def test_default_c_puct(self) -> None:
        """Default c_puct matches DEFAULT_C_PUCT constant."""
        policy = PUCTPolicy()
        assert policy.c_puct == DEFAULT_C_PUCT
        assert policy.c_puct == 1.5

    def test_custom_c_puct(self) -> None:
        """Custom c_puct value is stored correctly."""
        policy = PUCTPolicy(c_puct=3.0)
        assert policy.c_puct == 3.0

    def test_select_child_prefers_unvisited(self) -> None:
        """Unvisited children get high exploration bonus and are preferred."""
        policy = PUCTPolicy(c_puct=1.5)
        # 3 children: action 0 visited 10 times, action 1 visited 10 times,
        # action 2 never visited
        priors = np.array([0.33, 0.33, 0.34], dtype=np.float32)
        values = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        visits = np.array([10, 10, 0], dtype=np.int64)
        valid = np.ones(3, dtype=np.bool_)

        selected = policy.select_child(20, priors, values, visits, valid)
        # Action 2 has infinite exploration bonus (sqrt(20)/(1+0)) and Q=0
        assert selected == 2

    def test_select_child_converges_to_best_q(self) -> None:
        """With many visits, selection converges to best Q-value child."""
        policy = PUCTPolicy(c_puct=1.5)
        # All heavily visited; action 1 has best Q-value (-values in formula)
        priors = np.array([0.33, 0.33, 0.34], dtype=np.float32)
        values = np.array([0.2, -0.8, 0.3], dtype=np.float32)
        visits = np.array([1000, 1000, 1000], dtype=np.int64)
        valid = np.ones(3, dtype=np.bool_)

        selected = policy.select_child(3000, priors, values, visits, valid)
        # score = -Q + exploration. For action 1: -(-0.8) + small = 0.8 + small
        # For action 0: -(0.2) + small = -0.2 + small
        # For action 2: -(0.3) + small = -0.3 + small
        # Action 1 has the highest score due to its low (negative) Q-value
        assert selected == 1

    def test_select_child_respects_valid_mask(self) -> None:
        """Invalid actions are never selected."""
        policy = PUCTPolicy(c_puct=1.5)
        # Action 0 is invalid but would otherwise be the best choice (unvisited)
        priors = np.array([0.5, 0.3, 0.2], dtype=np.float32)
        values = np.array([0.0, 0.1, 0.2], dtype=np.float32)
        visits = np.array([0, 5, 5], dtype=np.int64)
        valid = np.array([False, True, True], dtype=np.bool_)

        selected = policy.select_child(10, priors, values, visits, valid)
        assert selected != 0
        assert valid[selected] is np.True_

    def test_select_child_single_valid_action(self) -> None:
        """With only one valid action, it must be selected."""
        policy = PUCTPolicy(c_puct=1.5)
        priors = np.array([0.1, 0.8, 0.1], dtype=np.float32)
        values = np.array([0.9, -0.5, 0.7], dtype=np.float32)
        visits = np.array([100, 1, 100], dtype=np.int64)
        valid = np.array([False, True, False], dtype=np.bool_)

        selected = policy.select_child(201, priors, values, visits, valid)
        assert selected == 1

    def test_select_child_higher_c_puct_increases_exploration(self) -> None:
        """Higher c_puct tilts selection toward less-visited children."""
        priors = np.array([0.5, 0.5], dtype=np.float32)
        # Action 0 has worse Q but fewer visits
        values = np.array([0.3, -0.5], dtype=np.float32)
        visits = np.array([2, 50], dtype=np.int64)
        valid = np.ones(2, dtype=np.bool_)

        # With low c_puct, might prefer action 1 (better Q via negamax)
        low_policy = PUCTPolicy(c_puct=0.01)
        low_policy.select_child(52, priors, values, visits, valid)

        # With high c_puct, should prefer action 0 (fewer visits, exploration bonus)
        high_policy = PUCTPolicy(c_puct=100.0)
        high_choice = high_policy.select_child(52, priors, values, visits, valid)

        assert high_choice == 0  # high exploration -> less-visited child

    def test_select_child_zero_parent_visits(self) -> None:
        """With 0 parent visits, exploration term is 0 and -Q dominates."""
        policy = PUCTPolicy(c_puct=1.5)
        priors = np.array([0.5, 0.5], dtype=np.float32)
        values = np.array([0.8, -0.3], dtype=np.float32)
        visits = np.array([0, 0], dtype=np.int64)
        valid = np.ones(2, dtype=np.bool_)

        selected = policy.select_child(0, priors, values, visits, valid)
        # scores = -Q + 0 = [-0.8, 0.3]. Action 1 wins.
        assert selected == 1

    def test_select_child_prior_influence(self) -> None:
        """Higher prior boosts exploration term for a child."""
        policy = PUCTPolicy(c_puct=1.5)
        # Same Q and visits, but action 0 has much higher prior
        priors = np.array([0.9, 0.1], dtype=np.float32)
        values = np.array([0.0, 0.0], dtype=np.float32)
        visits = np.array([5, 5], dtype=np.int64)
        valid = np.ones(2, dtype=np.bool_)

        selected = policy.select_child(10, priors, values, visits, valid)
        # Exploration for action 0: 1.5 * 0.9 * sqrt(10) / 6 > 1.5 * 0.1 * sqrt(10) / 6
        assert selected == 0

    def test_select_child_returns_int(self) -> None:
        """Return type is a Python int."""
        policy = PUCTPolicy()
        priors = np.array([0.5, 0.5], dtype=np.float32)
        values = np.zeros(2, dtype=np.float32)
        visits = np.zeros(2, dtype=np.int64)
        valid = np.ones(2, dtype=np.bool_)

        result = policy.select_child(0, priors, values, visits, valid)
        assert isinstance(result, int)

    def test_select_child_all_equal_selects_first(self) -> None:
        """When all scores are equal, argmax returns first index."""
        policy = PUCTPolicy(c_puct=1.5)
        priors = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        values = np.zeros(4, dtype=np.float32)
        visits = np.zeros(4, dtype=np.int64)
        valid = np.ones(4, dtype=np.bool_)

        selected = policy.select_child(0, priors, values, visits, valid)
        # All scores identical -> argmax returns 0
        assert selected == 0


# ============================================================================
# get_action_probabilities Tests
# ============================================================================
