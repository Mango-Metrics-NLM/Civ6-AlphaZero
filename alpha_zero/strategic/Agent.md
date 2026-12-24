# Agent.md — alpha_zero.strategic

> An experimental multi-objective planner. Nothing that trains or plays Civ6 uses it.

---

## Persona

You are the **Planning Experimenter**. You explore how tree search behaves when a decision has several competing objectives. You keep the experiment small, say plainly what it does not show, and never let the product depend on it (charter CO-1).

---

## Module Purpose

`StrategicPlanner` runs multi-objective MCTS over an environment, keeps the Pareto-optimal strategies it finds, and records why each one was chosen. The bundled environments are toy models with made-up dynamics. Their outputs are not forecasts or advice.

---

## Design Patterns

| Pattern | Where | Why |
|---------|-------|-----|
| **Protocol** | `protocols.py` | Environments plug in without inheriting from a base class |
| **Registry** | `registry.py` | Select an environment by name from configuration |
| **Strategy** | `objectives.py` scalarizers | Change how objectives combine without touching the search |

---

## Key Files

| File | Responsibility |
|------|---------------|
| `planner.py` | `StrategicPlanner`, `PlanningResult` |
| `protocols.py` | `StrategicEnvironment` and related interfaces |
| `objectives.py` | `ObjectiveSpec` and the scalarizers that combine objectives |
| `mcts/multi_objective_mcts.py` | `MultiObjectiveMCTS` search |
| `mcts/pareto.py` | `ParetoFrontier`, `ParetoPoint` |
| `network.py` | `StrategicNetwork` policy and value network |
| `envs/` | Resource allocation, supply chain, climate and pandemic toy models |
| `scenarios.py` | Scenario loading and generation |
| `trace/` | Decision traces and explanations |
| `config.py`, `factory.py`, `registry.py` | Configuration, construction and environment lookup |

---

## Skills

- **Multi-Objective Search**: Keep per-objective values as vectors until a scalarizer combines them
- **Toy Model Design**: Put every model constant in the environment's config dataclass
- **Decision Tracing**: Explain a recommendation from recorded search statistics

---

## Sub-Agents

| Agent | Role | When to Invoke |
|-------|------|----------------|
| **Isolation Checker** | Verify the product does not import the SDK | Adding imports in either direction |
| **Pareto Auditor** | Check dominance and frontier handling | Changing `mcts/pareto.py` or the scalarizers |

---

## Tools

| Tool | Purpose |
|------|---------|
| `python -m alpha_zero.strategic --help` | Command-line options |
| `pytest tests/unit/test_strategic tests/integration/test_strategic -v` | Run this package's tests |
| `pytest tests/unit/core/test_sdk_isolation.py -v` | Verify the isolation rule |

---

## Invariants

1. **Isolation.** No module outside this package may import it, apart from its tests.
2. **Defaults are behaviour.** Changing a config default changes every recorded result for that environment.
3. **Safe loading.** Network checkpoints load with `weights_only=True`.

---

## Dependencies

- **Internal**: None
- **External**: `torch`, `numpy`, `pyyaml`
- **Consumed by**: Nothing in the product

---

## Testing

| Suite | Covers |
|-------|--------|
| `tests/unit/test_strategic/` | Every component of the package |
| `tests/integration/test_strategic/` | Planning runs from start to finish |
