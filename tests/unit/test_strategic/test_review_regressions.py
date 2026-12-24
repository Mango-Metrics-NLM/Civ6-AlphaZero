"""Regressions for the review comments on PR 49 about ``alpha_zero.strategic``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from alpha_zero.strategic.envs.climate_negotiation import ClimateConfig, ClimateNegotiationEnv
from alpha_zero.strategic.envs.pandemic_response import PandemicConfig, PandemicResponseEnv
from alpha_zero.strategic.envs.resource_allocation import (
    ResourceAllocationConfig,
    ResourceAllocationEnv,
)
from alpha_zero.strategic.envs.supply_chain import SupplyChainConfig, SupplyChainEnv
from alpha_zero.strategic.mcts.multi_objective_mcts import (
    MultiObjectiveMCTS,
    MultiObjectiveMCTSConfig,
)
from alpha_zero.strategic.network import StrategicNetwork

CASES = [
    (ClimateConfig, ClimateNegotiationEnv, "tech_investment_cost_rate", 0.9),
    (ClimateConfig, ClimateNegotiationEnv, "carbon_cost_rate", 0.01),
    (PandemicConfig, PandemicResponseEnv, "vaccine_effectiveness", 5.0),
    (PandemicConfig, PandemicResponseEnv, "transmission_noise", 0.5),
    (ResourceAllocationConfig, ResourceAllocationEnv, "capacity_retention_rate", 0.2),
    (SupplyChainConfig, SupplyChainEnv, "demand_volatility_factor", 0.6),
]


def _total_rewards(env: Any) -> np.ndarray:
    env.reset(seed=5)
    rng = np.random.default_rng(5)
    total = np.zeros(3)
    done = False
    while not done:
        mask = np.asarray(env.get_valid_actions())
        result = env.step(int(rng.choice(np.flatnonzero(mask))))
        total += result.rewards
        done = result.done
    return total


@pytest.mark.parametrize(("config_cls", "env_cls", "name", "value"), CASES)
def test_model_constants_are_configurable(
    config_cls: Any, env_cls: Any, name: str, value: float
) -> None:
    default, changed = config_cls.from_dict({}), config_cls.from_dict({name: value})
    assert getattr(changed, name) == value != getattr(default, name)
    assert not np.allclose(_total_rewards(env_cls(default)), _total_rewards(env_cls(changed)))


def test_missing_observation_uses_the_networks_vector_size() -> None:
    network = StrategicNetwork(vector_dim=7, action_space_size=4, num_objectives=2)
    mcts = MultiObjectiveMCTS(MultiObjectiveMCTSConfig(), network=network, num_objectives=2)
    assert mcts._get_observation(object())["vector"].shape == (7,)
