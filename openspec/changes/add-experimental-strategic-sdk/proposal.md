# Add the experimental Strategic Planning SDK, isolated from the product

## Why

Pull requests 32 and 49 hold a domain-agnostic planning SDK written in February 2026. The
maintainer asked for them to be merged. Non-goal NG-6 calls this direction an experiment
outside the product, so it needs a carve-out and a rule that keeps it apart.

## What Changes

- The `src/` tree and the `alpha_zero/strategic/` package are added with their configs and
  tests, and an `sdk` extra (pydantic, structlog).
- No existing training, evaluation, bridge or deployment file changes. Where the pull requests
  edited one, the current `dev` version is kept.
- A test fails if product code imports either tree.
- Search, self-play and evaluation follow the player who moves, so an environment where one
  player takes several actions in a row gets correct value signs.
- Charter carve-out CO-1 against NG-6 is proposed. It has force only once the maintainer
  merges the pull request that adds it.

## Impact

- Affected specs: `strategic-sdk` (new).
- Affected code: `src/`, `alpha_zero/strategic/`, their tests, `pyproject.toml` (extras).
- The published package gains `alpha_zero.strategic`. `src/` is not packaged.
- No run is needed. The local completion program is unaffected.
