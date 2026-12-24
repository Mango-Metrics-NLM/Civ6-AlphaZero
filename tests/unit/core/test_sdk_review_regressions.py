"""Regressions for defects found while bringing the SDK up to date (PRs 32 and 49)."""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.adapters.civ6 import MicroCivAdapter
from src.cli import _get_default_registry
from src.core.config import (
    CurriculumConfig,
    CurriculumStage,
    MCTSConfig,
    SDKConfig,
    TrainingConfig,
)
from src.core.logging import configure_logging
from src.core.mcts.engine import MCTSEngine
from src.core.training.checkpoint import CheckpointManager
from src.core.training.curriculum import CurriculumScheduler
from src.core.training.evaluator import Evaluator, random_eval_fn
from src.core.training.learner import Learner
from src.core.training.orchestrator import TrainingOrchestrator
from src.core.training.self_play import SelfPlayCollector
from src.core.types import GameOutcome
from src.environments.mini_games import MiniResourceEnv, TacticalCombatEnv, TerritoryControlEnv

REPO_ROOT = Path(__file__).resolve().parents[3]
NUM_ACTIONS = 3


class ForcedWinEnv:
    """The mover wins at once by playing ``winning_action`` on their last action.

    ``actions_per_turn=None`` hides the player, so callers must assume strict
    alternation. Otherwise ``current_player`` changes only every that many actions,
    the way MicroCiv works.
    """

    action_space_size = NUM_ACTIONS

    def __init__(self, winning_action: int, actions_per_turn: int | None, win_at: int = 1) -> None:
        self.winning_action = winning_action
        self.actions_per_turn = actions_per_turn
        self.win_at = win_at
        self.steps = 0
        self.done = False

    @property
    def current_player(self) -> int | None:
        if self.actions_per_turn is None:
            return None
        return (self.steps // self.actions_per_turn) % 2

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        self.steps, self.done = 0, False
        return self.get_observation()

    def clone(self) -> ForcedWinEnv:
        other = ForcedWinEnv(self.winning_action, self.actions_per_turn, self.win_at)
        other.steps, other.done = self.steps, self.done
        return other

    def get_observation(self) -> dict[str, Any]:
        return {"spatial": np.zeros((1, 1, 1), np.float32), "vector": np.zeros(1, np.float32)}

    def get_valid_actions(self) -> np.ndarray:
        return np.ones(NUM_ACTIONS, dtype=np.bool_)

    def is_terminal(self) -> bool:
        return self.done

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.steps += 1
        self.done = self.steps >= self.win_at
        reward = 0.0
        if self.done:
            reward = 1.0 if action == self.winning_action else -1.0
        return self.get_observation(), reward, self.done, False, {}


# The winning index is swept so that argmax tie-breaking cannot pass this by luck.
@pytest.mark.parametrize("winning_action", range(NUM_ACTIONS))
@pytest.mark.parametrize(
    ("actions_per_turn", "win_at"), [(None, 1), (1, 1), (4, 1), (4, 2), (4, 3)]
)
def test_search_prefers_a_forced_win(
    winning_action: int, actions_per_turn: int | None, win_at: int
) -> None:
    env = ForcedWinEnv(winning_action, actions_per_turn, win_at)
    env.steps = win_at - 1 if actions_per_turn is None else 0
    engine = MCTSEngine(MCTSConfig(num_simulations=200), random_eval_fn)
    policy, value = engine.search(env, add_noise=False)
    assert value > 0
    if win_at == 1:
        assert policy[winning_action] > 0.6


@pytest.mark.parametrize(("actions_per_turn", "signs"), [(None, [1, -1, 1]), (4, [1, 1, 1])])
def test_self_play_values_follow_the_player(actions_per_turn: int | None, signs: list[int]) -> None:
    env = ForcedWinEnv(0, actions_per_turn, win_at=3)
    collector = SelfPlayCollector(random_eval_fn, MCTSConfig(num_simulations=4))
    trajectory = collector.play_game(env, seed=1)  # type: ignore[arg-type]
    outcome = 1.0 if trajectory.outcome is GameOutcome.win else -1.0
    assert [e.value for e in trajectory.examples] == [outcome * s for s in signs]


def test_microciv_adapter_reports_the_player() -> None:
    env = MicroCivAdapter(board_size=8)
    env.reset(seed=0)
    assert env.current_player == 0


def test_self_play_is_reproducible_from_its_seed() -> None:
    def play() -> list[np.ndarray]:
        collector = SelfPlayCollector(random_eval_fn, MCTSConfig(num_simulations=4), max_steps=8)
        return [e.policy for e in collector.play_game(MiniResourceEnv(), seed=3).examples]

    np.testing.assert_array_equal(play(), play())


@pytest.mark.parametrize("candidate_is_p1", [True, False])
@pytest.mark.parametrize("win_at", [1, 2])
def test_evaluation_credits_the_player_who_moved_last(candidate_is_p1: bool, win_at: int) -> None:
    def always_zero(spatial: Any, vector: Any, mask: Any) -> tuple[np.ndarray, float]:
        return np.array([1, 0, 0], np.float32), 0.0

    outcome = Evaluator(MCTSConfig(), seed=0)._play_eval_game(
        candidate_fn=always_zero,
        baseline_fn=always_zero,
        env_factory=lambda: ForcedWinEnv(0, None, win_at),  # type: ignore[arg-type,return-value]
        candidate_is_p1=candidate_is_p1,
        seed=0,
    )
    candidate_moved_last = candidate_is_p1 == (win_at == 1)
    assert outcome is (GameOutcome.win if candidate_moved_last else GameOutcome.loss)


def test_evaluator_can_search_for_the_candidate() -> None:
    evaluator = Evaluator(MCTSConfig(num_simulations=60), num_eval_games=1, seed=0, use_search=True)
    # Uniform priors only find the winning move through search
    result = evaluator.evaluate(random_eval_fn, lambda: ForcedWinEnv(2, None))  # type: ignore[arg-type,return-value]
    assert result.wins == 1


def test_stage_ends_at_max_iterations_and_elo_threshold_is_a_gain() -> None:
    stages = [
        CurriculumStage(name="a", environment="x", max_iterations=3),
        CurriculumStage(name="b", environment="y"),
    ]
    config = CurriculumConfig(stages=stages, promotion_elo_threshold=100.0, promotion_window=1)
    scheduler = CurriculumScheduler(config)
    assert [scheduler.record_iteration(elo=1050.0) for _ in range(3)] == [None, None, "b"]
    assert CurriculumScheduler(config).record_iteration(elo=1100.0) == "b"


def _curriculum_config(output_dir: Path) -> SDKConfig:
    return SDKConfig(
        mcts=MCTSConfig(num_simulations=2),
        training=TrainingConfig(
            batch_size=4,
            max_iterations=2,
            games_per_iteration=1,
            replay_buffer_size=200,
            eval_interval=1,
            eval_games=1,
            max_steps_per_game=5,
        ),
        curriculum=CurriculumConfig(
            stages=[
                CurriculumStage(name="a", environment="mini_resource", max_iterations=1),
                CurriculumStage(name="b", environment="territory_control"),
            ]
        ),
        output_dir=str(output_dir),
    )


def test_curriculum_stage_changes_the_environment(tmp_path: Path) -> None:
    registry = _get_default_registry()
    orchestrator = TrainingOrchestrator(
        config=_curriculum_config(tmp_path),
        env_factory=MiniResourceEnv,
        stage_env_factory=lambda name: lambda: registry.create(name),
    )
    assert isinstance(orchestrator._env_factory(), MiniResourceEnv)
    orchestrator.run()
    assert isinstance(orchestrator._env_factory(), TerritoryControlEnv)
    # Only the second stage's examples are left, so batches always stack
    assert {e.spatial.shape for e in orchestrator._buffer._buffer} == {
        TerritoryControlEnv().observation_spec.spatial_shape
    }


def test_stage_with_other_shapes_is_refused_when_there_is_a_network(tmp_path: Path) -> None:
    config = _curriculum_config(tmp_path)
    learner = Learner(config=config.training)
    learner._network = object()
    with pytest.raises(ValueError, match="shape differs"):
        TrainingOrchestrator(
            config=config,
            env_factory=TacticalCombatEnv,
            learner=learner,
            stage_env_factory=lambda name: MiniResourceEnv,
        )


def test_checkpoint_is_not_recorded_when_nothing_was_written(tmp_path: Path) -> None:
    manager = CheckpointManager(output_dir=tmp_path)
    manager.save(1, save_fn=lambda path: None, is_best=True)
    assert manager.all_checkpoints == []
    assert manager.best_iteration is None
    with pytest.raises(FileNotFoundError):
        manager.load(lambda path: None)


def test_units_never_share_a_cell() -> None:
    for seed in range(20):
        env = TacticalCombatEnv(board_size=4, num_units=4)
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while not env.is_terminal():
            alive = [u for side in env._units for u in side if u.alive]
            assert len({(u.row, u.col) for u in alive}) == len(alive)
            spatial = env.get_observation()["spatial"]
            assert spatial[0].sum() + spatial[2].sum() == len(alive)
            env.step(int(rng.choice(np.flatnonzero(env.get_valid_actions()))))


def test_too_many_units_for_a_row_is_refused() -> None:
    with pytest.raises(ValueError, match="num_units"):
        TacticalCombatEnv(board_size=2, num_units=3)


def test_reconfiguring_logging_closes_the_old_file(tmp_path: Path) -> None:
    root = logging.getLogger()
    saved, level = list(root.handlers), root.level
    root.handlers[:] = []
    try:
        configure_logging(log_dir=str(tmp_path))
        old = next(h for h in root.handlers if isinstance(h, logging.handlers.RotatingFileHandler))
        configure_logging()
        assert old.stream is None
        (tmp_path / "sdk.log").unlink()  # fails on Windows while the file is open
    finally:
        root.handlers[:] = saved
        root.setLevel(level)


def test_shipped_configs_match_the_registered_environments() -> None:
    registry = _get_default_registry()
    stages = yaml.safe_load((REPO_ROOT / "configs/curriculum/default.yaml").read_text())["stages"]
    for stage in stages:
        registry.create(stage["environment"])

    described = yaml.safe_load((REPO_ROOT / "configs/environment/mini_resource.yaml").read_text())
    env = MiniResourceEnv()
    observation = described["observation"]
    assert env.observation_spec.spatial_shape == (
        observation["spatial_channels"],
        observation["spatial_height"],
        observation["spatial_width"],
    )
    assert env.observation_spec.vector_dim == observation["vector_dim"]
    assert env.action_space_size == described["action_space"]["total_actions"]
