# local-operation

## ADDED Requirements

### Requirement: The workstation is ready before a registered run
A registered run card SHALL NOT be started until a readiness check on that machine has
passed: the card's `--probe` succeeds, every device the card names is visible, the run
environment matches the card's pins, no variable that overrides the search is set, the data
root is outside any cloud-synchronised folder, and automatic restarts are paused.

The probe checks the repository and OneDrive only, and does not read restart or sleep
settings. The readiness check SHALL therefore include a dated operator record, kept with the
run's evidence, that lists every sync client on the machine, states that the data root is
outside every folder those clients manage, and states until when restarts and sleep are
paused. A passing probe without that record MUST NOT count as ready.

#### Scenario: A registered GPU is missing
- **WHEN** a card names a CUDA device that torch cannot see
- **THEN** the run is not started, and the maintainer either restores the device or
  re-registers the section before any game is played

#### Scenario: The data root is inside a synchronised folder
- **WHEN** the data root resolves inside a folder that a sync client manages
- **THEN** the readiness check fails and names the path

#### Scenario: The probe passes but the operator record is missing
- **WHEN** `--probe` succeeds and no record covers the other sync clients, restarts and sleep
- **THEN** the machine is not ready and the registered run is not started

#### Scenario: A card still carries the placeholder commit
- **WHEN** a card's `sha` is all zeros
- **THEN** it is pinned locally to a merged commit that carries the registration in force
  before the probe, and that edit is not committed

### Requirement: The local baseline is green on the pinned toolchain
The machine that produces release evidence SHALL pass every suite and validator that
`make verify` names, on the pinned versions, before the release candidate is tagged. A
failure SHALL be fixed or recorded with its cause, and MUST NOT be waived because CI passes.

#### Scenario: A suite passes in CI and hangs locally
- **WHEN** a suite does not finish on the workstation
- **THEN** the release candidate is not tagged until the cause is found and recorded

### Requirement: The prohibited-action guard answers within its limit on Windows
The guard SHALL return a decision within its configured hook limit when a `python3` on PATH
does not return. It MUST deny when no working parser is found.

#### Scenario: python3 is an alias that never returns
- **WHEN** `python3` on PATH hangs and `python` works
- **THEN** the guard gives up on `python3`, uses `python`, and a push to a protected branch
  is denied within the hook limit

#### Scenario: No parser works
- **WHEN** neither `jq` nor any Python on PATH returns
- **THEN** the guard denies within the hook limit

### Requirement: Smoke tests are bounded
Every smoke test named in the success criteria SHALL finish within 60 seconds on the
workstation's CPU.

#### Scenario: The distributed dry run
- **WHEN** the distributed coordinator is started with `--dry_run`
- **THEN** it completes, saves a checkpoint, stops its actors and exits 0 within 60 seconds

### Requirement: Completion is claimed by level and by evidence
The project SHALL describe its state by the highest completion level whose evidence is
committed. The words "the agent learns" MUST NOT appear as a claim unless A1 and A1-R have
both passed under the registered verdict rule.

#### Scenario: A1 is inconclusive
- **WHEN** the registered interval contains 0.5
- **THEN** the result is published as inconclusive, no learning claim is made, the follow-ups
  in `docs/EVALUATION.md` section 7.1 come first in their registered order, and any larger
  run is registered as a new experiment

#### Scenario: A1 passes and A1-R does not
- **WHEN** A1 passes and A1-R fails or is inconclusive
- **THEN** both results are published and no learning claim is made

### Requirement: Live play is claimed only for a trained policy
A live-play result SHALL name the checkpoint, ruleset, difficulty, map settings and seed,
the turns played, and the commands refused. It MUST be compared with the scripted policy on
the same saved start, and MUST NOT be described as skill when it comes from an untrained
network.

#### Scenario: The game reports a blocker the bridge does not support
- **WHEN** a live game stops at an end-of-turn blocker the bridge cannot answer
- **THEN** the run is recorded as stopped at that turn with the blocker's name

#### Scenario: A person closes a pop-up during the run
- **WHEN** someone acts in the game window to let a live run continue
- **THEN** the result records the intervention and is not described as unattended
