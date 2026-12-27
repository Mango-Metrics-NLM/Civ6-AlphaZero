# strategic-sdk

## ADDED Requirements

### Requirement: The SDK is isolated from the product
No module in `alpha_zero/` outside `alpha_zero/strategic/`, and no module in `scripts/` or
`infra/`, SHALL import `src` or `alpha_zero.strategic`.

#### Scenario: Product code imports the SDK
- **WHEN** a module outside the SDK imports `alpha_zero.strategic` or `src`
- **THEN** `tests/unit/core/test_sdk_isolation.py` fails and names the module

### Requirement: Values follow the player to move
SDK search, self-play targets and evaluation SHALL change a value's sign only where the player
to move changes. When an environment does not report its player, they SHALL assume that players
alternate after every action.

#### Scenario: One player acts several times in a row
- **WHEN** the environment reports the same `current_player` before and after an action
- **THEN** the value keeps its sign across that action

#### Scenario: A winning move is available
- **WHEN** one action wins at once and the others lose
- **THEN** search gives that action most of its visits, whatever its index
