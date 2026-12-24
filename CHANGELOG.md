# Changelog

All notable changes to the Civ6 AlphaZero project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Experimental Strategic Planning SDK: the `src/` tree and `alpha_zero/strategic/` (from pull requests 32 and 49), with a new `sdk` extra. Training, evaluation and the Civ6 bridge do not use it, and a test enforces that. It relies on charter carve-out CO-1, which is proposed until the maintainer merges it.

## [2.1.0] - 2026-11-26

Dual-GPU T0b calibration, live Steam Civ6 41-turn baseline & GM-B11 census, branch-flow hardening, and bridge decomposition; the registered A1 / A1-R evaluation verdict is recorded in [docs/evidence/release_v2_1_0/report.md](docs/evidence/release_v2_1_0/report.md).

### Fixed
- Eliminated `FireTunerClient._handshake()` and `run_lua()` starvation under 1 Hz `AZ_HB:` heartbeat chatter on live Win64 Civ6 (`90.58s` timeout -> `~844–1000 ms` handshake).
- Replaced three `assert self._sock is not None` statements in `alpha_zero/bridge/tuner_socket_bridge.py` with `_require_socket()` raising `FireTunerError` (fixes `runtime_asserts` debt ratchet), narrowed LSQ receive exception handling to `TimeoutError`, validated positive finite timing inputs, and added debug logging in `_drain()`.

### Changed
- Filled `docs/EVALUATION.md` Section 7.1's `pending T0b` slots (`**Branch in force: 40.**`, measured positive-control reference `303/255/42`, score `0.7175`, `95%` hull `[0.6912, 0.7421]`, `P(40)=0.0166 [0.0030, 0.0493]`, `P(60)=0.0010`), appended the registration-log row (`c1d22e37141c693de40f1916a84f819f8e0810478a4d978765040788c30e75d3`), and updated `alpha_zero/evaluation/a1_registration.py::REGISTRATION_DIGEST` plus registration regression fixtures.
- Decomposed `alpha_zero/cloud/gcp/vertex_orchestrator.py` (`main()` `248` statements -> `< 65`) and `alpha_zero/cloud/gcp/training_worker.py` (`main()` `168` statements -> `< 65`) into single-purpose typed helpers, removing the last two `PLR0915` burndown exceptions from `pyproject.toml` (`functions_over_max_statements: 2 -> 0`, `ruff_per_file_ignores: 25 -> 23`) and marking `openspec/changes/harden-governance-gates/tasks.md` Tasks `4.3–4.5` complete.
- Added `FireTunerTimingConfig` (`from_handshake_quiet()`, `from_env()` with `CIV6_BRIDGE_TUNER_HANDSHAKE_QUIET_S`) in `alpha_zero/bridge/tuner_socket_bridge.py`.
- Decomposed `alpha_zero/bridge/protocol.py` (`2,013` LOC) into acyclic modules `alpha_zero/bridge/protocol_validation.py` (Layer 0) and `alpha_zero/bridge/protocol_entities.py` (Layer 1) behind the backwards-compatible `protocol.py` facade (`<600` LOC).
- Synced `docs/architecture/C4_ARCHITECTURE.md`, `docs/LIVE_CIV6.md`, `README.md`, `alpha_zero/bridge/Agent.md`, `.claude/README.md`, `.claude/hooks/readonly_shell_guard.sh`, `.gitleaks.toml`, `kb/sessions/*.state.json`, and `docs/evidence/tech_debt_baseline/baseline.json`.

### Added
- Added `.gitattributes` enforcing `*.sh text eol=lf` so Windows checkouts do not inject CRLF into maintainer/hook scripts.
- Added committed T0b dual-GPU calibration evidence under `docs/evidence/t0b_calibration/` (`README.md`, `calibration_summary.json`, `determinism.json`, `run.json`, `throughput.json`, `throughput_cuda1.json`, `throughput_cpu.json`, indexed in `docs/evidence/README.md` and `docs/README.md`) recording `REPRODUCED` GPU determinism across separate processes on `cuda:0` (`RTX 5060 Ti`) and `cuda:1` (`RTX 5060`) under `torch==2.11.0+cu128`, wall-clock calibration (`6.1 h` one-card A1 ETA), and `600`-game positive-control baseline (`Branch in force: 40`).
- Added committed live Civ6 baseline & `GM-B11` expressivity census evidence under `docs/evidence/live_civ6_baseline/` (`README.md`, `census_summary.json`, indexed in `docs/evidence/README.md` and `docs/README.md`) recording the 41-turn Steam DX12 Japan verification (`1.1.0-a3905895`), **Item 29** 10-turn autonomous `--mode civ6` exit-`0` soak (`Turns 9–19`, `234` commands/acks, `0` errors), **Item 13** multi-turn `unit_move`, `research_civic` (`CIVIC_FOREIGN_TRADE`), **Item 11** peaceful `unit_attack` war-check refusal (`WOULD_START_WAR`), **Item 12a** full-movement occupied-peaceful `unit_move` refusal (`WOULD_START_WAR`), empirical `unit_sleep`/`city_buy`/`unit_build`/`city_citizen` outcomes, `AdvisorPopup` AI-turn pause root cause, and the preregistered `GM-B11` `verdict: "stop"` (`E1=0.2667 < 0.30` at board `8` across `41` non-void states, `11` after turn `30`).
- Added `.claude/skills/branch-hygiene-audit/SKILL.md` for repeatable pre-PR branch hygiene, coverage, debt ratchet, and governance audits, and updated `.claude/skills/live-civ6-verify/SKILL.md` with mid-turn FireTuner re-arm, `produce` dict schema, and `Lua.log` rotation guidance.
- Added `tests/unit/test_bridge_protocol_split_backcompat.py` (re-export identity + AST acyclicity & `<1000` LOC guard) and expanded `tests/unit/test_tuner_socket_bridge.py` (`>=95%` coverage).

### Archived
- Archived `openspec/changes/harden-governance-gates/` -> `openspec/changes/archive/2026-11-26-harden-governance-gates/` and merged its four `validation-gates` requirements into `openspec/specs/validation-gates/spec.md`.

## [2.0.1] - 2026-11-25

Local-first operation and the dev/qa/main release model (plan:
[`kb/specs/20261111-local-first-and-branching-plan.md`](kb/specs/20261111-local-first-and-branching-plan.md)).
The A1 learning run is registered, not run: no verdict exists yet.

### Improved (code hygiene, security, decomposition, & release readiness, 2026-11-25)
- **Security & subprocess hardening (`scripts/local_muzero_launcher.py`):** Replaced conditional `shell=True` in `run_command` and worker `subprocess.Popen` with `shell=False`, eliminating Bandit High `B602` findings across the codebase (`0` High across `alpha_zero/`, `scripts/`, and `infra/`), and defaulted `--project` / `--bucket` via `CIV6AZ_VERTEX_PROJECT` / `CIV6AZ_GCS_BUCKET` with debug logging (`tests/scripts/test_local_muzero_launcher_security.py`).
- **God-file & complexity decomposition:** Extracted `WandbCompatAdapter` from `alpha_zero/monitoring/mlflow_logger.py` (`1,421 -> 959` lines) into `alpha_zero/monitoring/wandb_compat.py` behind PEP 562 lazy re-export (`mlflow_logger.WandbCompatAdapter` & `alpha_zero.monitoring.WandbCompatAdapter`), keeping `files_over_1000_lines` down (`23 -> 22`) and zero play-path impact (`tests/unit/test_monitoring/test_wandb_compat_backcompat.py`); decomposed `run_enhanced_training()` in `scripts/run_enhanced_training.py` into single-purpose helpers, removing its `PLR0915` exception in `pyproject.toml` (`tests/scripts/test_run_enhanced_training_helpers.py`).
- **Release readiness gate & governance sync:** Added stdlib-only deterministic `scripts/check_release_readiness.py` (R1–R6 checks; exposed via `make check-release-readiness`, `make validate`, eleven vetted checkers in `.claude/hooks/readonly_shell_guard.sh`, and `public-release-audit` skill), synced `.claude/hooks/posttooluse_governance.sh` doc-sync paths (dropping deleted `setup.py`), aligned `.gitignore`/`.dockerignore`/`.gitleaks.toml` for `mypy_output.txt` and `cutover/`, and ratcheted `coverage-floors.json` (`alpha_zero/cloud` `58% -> 59%`) and `docs/evidence/tech_debt_baseline/baseline.json`.

### Fixed (post-sync Windows/GPU verification, 2026-11-24)
- **Physical `cd -P` across symlinks / NTFS junctions (`.claude/hooks/_guard_state.sh`):** Updated `cd_resolve` so `cd -P` (`$3 = 1`) resolves relative/POSIX paths physically via `cd -P ... && pwd -P` rather than passing a relative `-C fl/..` chain that Win32 `git.exe` collapsed lexically back to the starting repo (D-4); added bidirectional junction regression tests in `tests/regression/test_post_sync_defects_regression.py`.
- **Windows governance & census test portability:** Preserved host `os.name` after Windows simulation in `tests/governance/test_guard_decision_json_portability.py` (D-1); avoided Git for Windows' `/mingw64/bin`-injecting launcher (`Git\bin\bash.exe`) and WindowsApps alias copies in `tests/governance/test_guard_push_merged_branch.py::test_git_missing_from_path_does_not_ask_or_crash` by invoking `Git\usr\bin\bash.exe` with git-free PATH directories (D-2); added NTFS hard-link fallback when `symlink_to` lacks Windows privilege in `tests/scripts/test_census_duplicate_inputs.py` (D-3).
- **Opt-in GPU skip gate (`tests/fixtures/gpu_skip_gate.py`, `tests/conftest.py`):** Added `CIV6AZ_REQUIRE_GPU=<n>` (and `CIV6AZ_GPU_SKIP_PATTERN`, default `cuda|gpu|device`) to fail sessions with fewer than `<n>` CUDA devices and convert silent GPU/CUDA skips into failures without affecting CPU-only CI runs when unset; added `tests/regression/test_gpu_skip_gate_aqa.py` and wired `make test-gpu` (`Makefile`, `CLAUDE.md`, `.claude/skills/gpu-verify/SKILL.md`, `tests/Agent.md`).
- **Narrow-critic hardening (D-5):** Extended `cd_resolve` (`cd -P`) physical resolution to Windows drive paths (`C:/...`) while refusing to resolve `//` UNC shares and stripping trailing slashes; hardened `gpu_skip_gate` plugin registration by object (`is_registered`), empty `CIV6AZ_GPU_SKIP_PATTERN` fallback to default, subprocess `PYTEST_ADDOPTS`/`CIV6AZ_GPU_SKIP_PATTERN` isolation, and `Git\usr\bin\bash.exe` resolution in `test_guard_push_merged_branch.py`.

### Added
- **Reusable operational verification skills & Makefile targets (`.claude/skills/`, `Makefile`, `scripts/`):**
  - Added `.claude/skills/live-civ6-verify/SKILL.md` (Lua bundle check, `lupa` Lua 5.1 parity tests, Steam mod install & SHA-256 verification, live command probes, `GameInfo` capture) and `.claude/skills/gpu-verify/SKILL.md` (pinned dual-GPU CUDA determinism & run-card preflight workflow), updating `.claude/README.md` (`13` skills) and enterprise governance tests (`tests/governance/test_skill_frontmatter_contract.py`).
  - Added `scripts/install_civ6_mod.py --check` (`verify_mod_installation` with `--verbose` per-file SHA-256 diagnostics) and `Makefile` targets `check-mod-install` and `test-lua`.
  - Added `alpha_zero/local/gameplay_config.py` (extracted from `alpha_zero/civ6_local.py`) and `BridgeConfig.from_live_env()` + public `get_default_comm_dir()` / `get_default_civ6_log_path()` helpers in `alpha_zero/bridge/config.py`.
  - Added `-v` / `--verbose` stderr diagnostics to `scripts/live_command_check.py`, eliminated its transitive `torch`/`numpy` cold-import via `alpha_zero.bridge.config`, and expanded `tests/regression/test_gm_bridge_and_gpu_e2e_aqa.py` with un-mocked live-Civ6 Lua parity and Windows portability invariants.

### Changed (making peace and denouncing are gated, 2026-11-24)
- **Settings.** The mod refuses the `diplomacy` sub-actions MAKE_PEACE and DENOUNCE with `DIPLOMACY_TURNED_OFF`, sending nothing, unless the new settings `ALLOW_MAKE_PEACE` / `ALLOW_DENOUNCE` (`Config.lua`, off by default) are the boolean `true`. Before, both were sent whatever the settings.
- **The game decides.** With a setting on, the target must be a major civilization (`IsMajor` answers `true`; barbarians, city-states and free cities are refused with `OPERATION_REFUSED`); peace is then sent only while `IsAtWarWith` answers `true`, a denouncement only when `HasMet` answers `true` and `IsAtWarWith` `false` (`OPERATION_REFUSED` otherwise). Where the game cannot be asked (no such player or diplomacy object, a missing method, a raising call, an answer that is not a boolean, for `IsMajor` as for the others) the answer is `EXECUTION_FAILED`, "Cannot ask the game ...", and nothing is sent.
- **Self-target.** Any diplomacy command aimed at the acting player, declaring war and the deferred sub-actions included, is `INVALID_TARGET`, checked before anything else. Declaring war is otherwise unchanged. A success answer means the game was asked, not that peace or the denouncement happened. Neither action is offered. Not run in a real game.

### Changed (push guard gaps, 2026-11-24)
- **Tag pushes by other names.** `pretooluse_guard.sh` denies a push whose source git resolves to a tag in the repository the push runs in (`v2.0.0` when that tag exists, `tags/v2.0.0`, a name that is both a branch and a tag, `v2.0.0^{tag}`), and an unqualified deletion (`:v9`, `--delete v9`) asks unless a remote-tracking branch of that name exists and no tag does, because git may delete the remote tag. The remote word never counts as a refspec.
- **The repository and branch a command acts on.** The protected-branch deny follows a `cd` earlier in the command (`&&`, `;`, a newline and the left side of `||` carry it), `env -C`, git's `-C` and `--git-dir`, `GIT_DIR` (as a prefix, through `env`, `export` or PowerShell's `$env:`), and an earlier `git switch`/`git checkout` in the same command. The branch is read without `--short`, which a tag of the same name turned into `heads/main`. A repository or branch it cannot follow (a variable, `cd -`, `pushd`, a `cd` after `&` or on the right of `||`, `git switch -`) makes a commit or push an ask.
- **Pushes of many branches.** A refspec containing `*`, git's matching refspec `:`, `--prune`, git's abbreviations of `--all`, `--branches`, `--mirror`, `--tags`, `--follow-tags` and `--prune`, and `-c`/`--config-env` setting `push.followTags`, `push.default=matching`, `remote.<x>.push` or `remote.<x>.mirror` are denied like `--all`.
- **Parsing.** Redirections (`>/dev/null`, `2>&1`, `&>f`) are not arguments and their `&` is not a separator; quoted global options (`git "--no-pager" push`) and shell keywords (`then`, `do`, `!`) no longer hide a command.
- **Decision JSON.** Built by jq, then python, then a fixed string, as in `readonly_shell_guard.sh`; hand-escaping let a byte that is not UTF-8 make the output invalid JSON, which Claude Code ignores.
- **Review round 1.** A `git switch`/`git checkout`, `cd`, `Set-Location`, `pushd`, `export GIT_DIR` or `$env:GIT_DIR` decides a later commit's branch or directory only through `&&` or `X || exit`; after `;`, a newline, `||`, `|` or `&` a protected starting branch or directory asks (`git switch feature; git commit` and `cd f; git commit` on `main` now ask: use `&&`). Branch changes are kept per repository, and a `cd` or `export GIT_DIR` inside `( ... )` or `$( ... )` ends at the `)` when the quoting is unambiguous. An independent probe then found: line continuations hid commands (`git \<newline>commit`, now joined); a `cd` in a child shell, a pipeline element or under `timeout`/`nohup`/`env` was carried (it no longer is); `git checkout <b> <path>`, `--help`, `-t origin/main` and `ma\in` were misread; a `cd` through a symbolic link was resolved physically (now logically, as bash does); `$'...'` and heredocs could forge the parentheses; `!`, `|| return` and a quoted `|| exit` read as certain; other `GIT_DIR` forms now make later commits ask; a command past 200 segments or 40 git queries is judged without git queries (a deny still denies) and otherwise asks, and past 500 segments it asks, rather than risk the hook timeout. A re-review and Copilot's second review then fixed: a backslash ending a comment read as a continuation, a quoted `export "GIT_DIR=..."`, `git checkout main --`, `set -P` and CDPATH (now ask), quoted operands with spaces (`git -C "/x y" commit`), and `env -S "..."`.
- **Layout.** The git rules moved to `.claude/hooks/_guard_git.sh`, sourced by the guard after its EXIT trap, so a missing file is a deny. All of it remains an accident net, not a control.

### Changed (agent harness guards, 2026-11-23)
- **Push guard.** `pretooluse_guard.sh` asks before a `git push` to `origin` of a commit that is already on a protected branch, when the destination has no remote-tracking ref or one that is itself fully merged into that branch. That is what pushing the name of a merged and deleted branch does, also when git has kept its stale tracking ref. It is a convenience net, not a control: it reads local refs only, runs after every deny rule and does not ask when a git query fails. For `git -C <dir> push` the new ask's queries run in that directory; the deny rules are unchanged.
- **QA shell.** `readonly_shell_guard.sh --qa` accepts `CIV6AZ_REQUIRE_LUA=1` before `python -m pytest`, once, in either order with `OMP_NUM_THREADS=<digits>`, so the test role can make a missing `lupa` a failure. A prefix in front of any other command is now denied, `OMP_NUM_THREADS=2 git log` included.
- **Session state.** `scripts/validate_kb.py` (K6) fails a state file whose `resume_pointers.next_steps` is not a list of at most five non-empty strings. The three handoff skills and CLAUDE.md section 14.5 say so.
- **Negative-control skill.** The backup is of the file as it is, in the scratchpad or a temporary directory; the restore is a copy checked against the backup by its printed literal path; generated files (the Lua bundle) are backed up and restored too. The skill forbids undoing a planted defect with git, which loses uncommitted work in the same file.

### Added (zero-game measurements, GM-B11, 2026-11-23)
- **Expressivity census.** `scripts/census_search_expressivity.py` reads a real game's `Lua.log` and counts, at boards 8 and 16, how much of what the game offered the search-in-the-simulator could have said at all (four quantities and a stop rule, pre-registered in `kb/specs/20261123-expressivity-census-preregistration.md`). It plays no game. **No census number exists yet**: it needs a log of at least 40 measured turns, 10 after turn 30, with the mod version and who played recorded; on any other input the stop rule reads "not decided". A state the live parser had to repair (it drops invalid entries and keeps the rest) is void, not measured.
- `alpha_zero/bridge/log_tailer.py::iter_log_states`: every complete state of a log, once, never one that lost a piece. `StateConverter.cell_of`: the board cell of a game tile.
- **Three-arm asymmetry probe** (`tests/unit/test_bridge_search_asymmetry_probe.py`, slow, 2,430 searches, zero games): the result is **vacuous**. On none of its positions did a search line reach the loss of the player's last piece, so it does not say whether losing-only endings make the search avoid contact. Result, wording and why no follow-up is registered: `kb/specs/20261123-three-arm-probe-result.md`.
### Changed (the mod refuses where it cannot ask, GM-B9 and GM-B10, 2026-11-23)
- **End of turn.** When the game cannot be asked what blocks the turn, `end_turn` answers `END_TURN_BLOCKED` naming `ENDTURN_BLOCKING_NOT_ASKABLE`, sends nothing, and the exported state carries that blocker. Before, "could not ask" read as "nothing blocks".
- **War.** A war-check answer the mod does not understand refuses the move or attack; a keyed non-empty table counts as a war. The declare-war command is refused unless the new setting `ALLOW_DECLARE_WAR` is on (off by default).
- **Offers.** With `OBSERVE_ALL_PLAYERS` off (the default) no attack or ranged attack is offered; one sent by hand is still carried out.
- **Player id.** The bridge uses `Game.GetLocalPlayer()`, then the game's own player list; `PlayerManager.GetWasEverAliveCount` is no longer called.
- **Tests.** The stand-in for the game now models, by default, what the live session of 2026-11-21 showed; the old readings are named overrides.
- **Message.** The `--mcts` refusal no longer says the translator is missing.
- Not run in a real game.

### Changed (bridge track close-out, 2026-11-23; docs, kb and OpenSpec only)
- **One live-status table.** `docs/LIVE_CIV6.md` gains "Status at a glance": per capability, whether it is built, tested on the stand-in for the game, or seen in a real game (with date), and a status per checklist item. `README.md`, `ROADMAP.md` and `CLAUDE.md` link to it. Two checklist items that had been numbered 7 and 8 a second time are now 28 and 29.
- **Corrected statements.** The reason `--mode civ6 --mcts` is refused is no longer "no translator" (it exists since GM-B6a) but: no trained checkpoint, no live run of the search path, no registered comparison. ROADMAP M3 reads "built; not validated". The turn-cycle stall (LF-H1) reads "leading cause seen once; the fix is unconfirmed". The refusal's message in the code still names the translator; it is corrected with the next bridge change.
- **Evidence index.** `docs/evidence/README.md` records the live session of 2026-11-21 as having no committed artifact, and lists what has never been measured.
- **OpenSpec.** Six merged changes archived. `civ6-bridge` gains 17 requirements; "Live search mode refuses until an action translator exists" is replaced by "Live search mode is refused at start-up"; the war requirement covers moves and attacks only and names the two gaps it does not close; the behaviour found in the live session is recorded. New baseline `game-rules`.
- **Registered, not built:** gap rows B9 (four places where the mod goes ahead when it should refuse), B10 (the stand-in's defaults model what the live session disproved), B11 (a zero-game census of what the search's simulator can express). Bridge features are frozen until A1 has run.

### Changed (pre-PR decomposition & hygiene)
- **God-file decomposition (`alpha_zero/civ6_local.py` -> `alpha_zero/local/gameplay_config.py`):** lowered `files_over_1000_lines` (`24 -> 23`) while preserving 100% backwards-compatible re-exports in `alpha_zero/civ6_local.py` and removing hardcoded demo action-space / transport literals (`DEFAULT_DEMO_*`, `DEFAULT_COMMAND_TRANSPORT`, `DEFAULT_TUNER_HOST`, `DEFAULT_TUNER_PORT`).
- **Pre-PR repo hygiene (`.gitignore`, `.dockerignore`, `.gitleaks.toml`, `.pre-commit-config.yaml`):** ignored runtime `gameinfo.json` and generated `bandit-report.json` / `bandit-medium-report.json` across git, Docker context, and gitleaks path allowlists; expanded `.pre-commit-config.yaml`'s `check-doc-sync` `files:` filter (retaining `CLAUDE.md`) to cover `ROADMAP.md`, `PROJECT_CHARTER.md`, `SUPPORT.md`, `SECURITY.md`, `GOVERNANCE.md`, `.github/workflows/ci.yml`, `.claude/skills/`, and package `__init__.py` modules.

### Changed (BREAKING)
- `evaluate_against_random` (`alpha_zero/training_civ6.py`) returns the full `ScoreSummary` from `evaluation/scoring.py` instead of the float `wins / games`, which scored every draw as a loss. `evaluate_win_rate_against_random` is the deprecated float shim: it returns the old value and emits a `DeprecationWarning`.
- Game runners refuse a worst case over 1,000 games (`alpha_zero/utils/game_budget.py`): every runner except the distributed coordinator prices itself after resolving its CLI, preset, YAML and environment, and exits 2 over the cap. A bare `python -m alpha_zero.training_civ6` prices at 10,200 and is refused; `--dry_run` prices at 8. `--max_games` can only lower the cap; `--approval_ref <issue>` raises it and is recorded, not verified. `scripts/run_civ6_ai.py`'s hard-coded 100 x 100 games is now 10 x 10. The coordinator's own `--max_games` stays unpriced (distributed coordination is confirm-first; the PreToolUse guard asks on it).
- The web UI and the inference server bind `127.0.0.1` with loopback-only CORS by default (`alpha_zero/utils/network.py`); a non-loopback bind is opt-in (`WebConfig.host`, `INFERENCE_HOST`) and logged as a warning. The production web preset is loopback; `Dockerfile.inference` sets its container bind explicitly.

### Changed
- **What the mod tells the agent about tiles and targets it cannot see (GM-B8a; changes live behaviour; not run in a real game).** A tile that is not visible now is exported without its owner, improvement, resource and yields (it used to carry the current ones); with no visibility table nothing is reported visible (it used to be everything); an attack is offered and carried out only on an occupant the player sees, and a refused move no longer says what holds a tile when the player cannot see it.
- **The mod offers exactly what it will carry out, and production is chosen by name (GM-B7b; changes live behaviour; not run in a real game).** The exporter's legal actions are now what the executor's own check accepts (`AlphaZeroActionExecutor.Check`, a dry run of the executor): move targets come from the game's adjacency (`Map.GetAdjacentPlot`) instead of a hand table that was wrong for both row parities, occupied and impassable tiles are not offered, an attack is not offered where it would start a war, and a city's choices are asked by hash in the strict form and listed by type name, without items that need a plot. On the Python side `alpha_zero/bridge/production_slots.py` gives an offered item the slot of its position among the offered items of its kind and puts the name in the command; the old mapping used Python's salted `hash()` into 200 buckets, so the slot changed between processes, names could collide, and in `civ6_local`'s 20-slot action space most items fell outside the slots. A production slot nothing was offered at is refused instead of being sent as a bare number, and items beyond the slots are counted (`ActionConverter.production_stats`).
- **Eight of the mod's commands are requested the way the game's own UI requests them (GM-B7a; changes live behaviour; not run in a real game): move, attack, ranged attack, skip, fortify, sleep, found city and city production.** `unit_build`, `unit_promote`, `city_buy` and `city_citizen` are unchanged and still written from memory. Read against the game's UI scripts, a move named an operation type the game does not have (`MOVETO`) and a production order carried a raw id (both certain); skip, fortify and sleep were sent as unit commands under names the UI does not use (likely wrong, not proven). Now a unit action is found by type name in `GameInfo.UnitOperations` / `GameInfo.UnitCommands`, requested by the row's hash, and only after the game's strict check accepts it; a refusal answers `OPERATION_REFUSED` with the game's reason. A move carries no attack modifier; a move or attack that would start a war answers `WOULD_START_WAR` and is not sent. `city_produce` accepts a type name (`"UNIT_WARRIOR"`) or a row index and sends the row's hash with the exclusive insert mode; districts and buildings that need placement (wonders) are refused. The mod exports the next state `STATE_EXPORT_DELAY_TICKS` frames after a command (default 2) instead of in the same frame, keeps listening for `COMMAND_TIMEOUT` seconds after the last command instead of after the turn's start, and after `MAX_COMMANDS_PER_TURN` commands (default 200) accepts only `end_turn`, except commands that answer an open end-of-turn choice (up to twice the cap). Success messages now say "requested". Evidence and plan: `kb/specs/20261120-live-command-layer-plan.md`.
- **Pre-PR governance, harness, hygiene, and dual-GPU AQA hardening (`scripts/`, `.claude/`, `Makefile`, `.pre-commit-config.yaml`, `.dockerignore`, `.gitignore`, `.gitleaks.toml`):**
  - Unified sorted findings (`issues.sort`), canonical sorted `--json` (`sort_keys=True`), and `--verbose` structured stderr logging across all six governance validators (`scripts/validate_kb.py`, `scripts/validate_openspec.py`, `scripts/check_doc_sync.py`, plus `sort_keys=True`/sorted `issues` in `scripts/validate_agents.py` to match `validate_skills.py` and `validate_claude_agents.py`), and exposed `--verbose` in `.claude/hooks/readonly_shell_guard.sh`.
  - Wired `scripts/build_lua_bundle.py --check` into `Makefile` (`check-lua-bundle` / `validate`), `.pre-commit-config.yaml`, and `.claude/hooks/posttooluse_governance.sh` for `mod/AlphaZeroAI/` edits; added optional `lupa` reporting to `.claude/hooks/sessionstart_bootstrap.sh`.
  - Removed the orphaned duplicate comment block in `.gitignore`, excluded local MLflow/eval scratch outputs (`mlruns/`, `mlflow.db*`, `mlartifacts/`, `eval_results/`) in `.dockerignore`, and added `venv.*/`, `mlartifacts/`, and `eval_results/` allowlist patterns in `.gitleaks.toml`.
  - Added zero-skip regression/AQA suite `tests/regression/test_gm_bridge_and_gpu_e2e_aqa.py` covering seeded `run_selfplay` / `run_muzero_selfplay` determinism across CPU + live CUDA GPUs, un-mocked multi-device training/checkpoint invariants, and `alpha_zero.rules` -> bridge -> `Civ6NetworkV2` -> `lupa` Lua 5.1 command execution.
- **Governance validators & harness portability (`scripts/`, `.claude/hooks/`, `Makefile`):** `validate_skills.py` and `validate_claude_agents.py` now emit deterministic sorted findings, canonical `--json` (`sort_keys=True`), and `--verbose` structured logs matching the sibling validators; `.claude/hooks/readonly_shell_guard.sh` mirrors the new options. `Makefile` and `.claude/hooks/{posttooluse_governance,posttooluse_lint,sessionstart_bootstrap,precompact_state}.sh` resolve a real Python ≥ 3.11 interpreter (avoiding the Windows Store `python3` alias), and `tests/governance/_bash.py` resolves Git Bash directly on Windows without falling into the WSL `System32\bash.exe` stub. `posttooluse_governance.sh` also routes `CITATION.cff` edits to `check_doc_sync.py`.
- **`Agent.md` warning burndown (`22 -> 0`):** fixed factual drifts (`alpha_zero/monitoring/Agent.md` 15 evaluation metrics, `alpha_zero/opponents/Agent.md` exports, `alpha_zero/cloud/Agent.md` `make local-smoke`, `alpha_zero/utils/Agent.md` `RAGClient`/W&B status, `tests/Agent.md` module counts) and added missing conventional sections across all six remaining incomplete `Agent.md` files, ratcheting `tests/governance/agent_warning_baseline.json` `max_warnings` to `0`.
- **Single-source AST tree walk & repo hygiene:** `scripts/measure_debt.py` delegates to `scripts/audit_import_graph.py:iter_python_files` instead of duplicating `os.walk`; both `audit_import_graph.py` and `alpha_zero/utils/agent_tools.py:CodeExplorer` prune PEP 405 virtual environments (`pyvenv.cfg`) and linked git worktrees (`.git` files/worktree dirs). `.gitignore`, `.dockerignore`, and `.gitleaks.toml` cover `.venv*/`, `venv*/`, `.worktrees/`, `worktrees/`, and `.claude/scheduled_tasks.lock` without exempting `.env*` secrets.
- **Registered runs are GPU-first.** Section 7.1 of `docs/EVALUATION.md` was re-registered three times before any A1-family run (maintainer instruction, PR #138). Training and its self-play run on `cuda:0`, every arena arm on `cuda:1` (was `cpu`). The torch build (`torch==2.11.0+cu128`, from the `cu128` index) and the name of the GPU at each ordinal are registered in a machine-readable `a1-devices` block; `configs/run_cards/a1.yaml`, `a1r.yaml` and `t0b.yaml` carry exactly those values and a test holds them equal. A run on another build, device order or GPU is VOID. A pin that names its build (`+cu128`) is compared with the installed `torch.__version__` in full, so another CUDA variant of the same release is refused; a pin without a tag is compared on the public version, as before.
- **A re-run after an interruption is a reproduction check** (section 7.1 "After a VOID"). Every component the interrupted attempt finished is compared with the re-run's by `python -m alpha_zero.evaluation.reproduction compare`; a re-run that differs cannot PASS (a PASS row reads as INCONCLUSIVE) and forces a new confirmatory seed pair. GPU reproduction itself is a precondition: T0b's first invocation, `determinism` (`scripts/check_determinism.py`), must report `REPRODUCED` on the registered devices before any A1-family run. T0b prices at 660 games (was 604): the check (48) and two extra 4-game timings on `cuda:1` and `cpu`.
- Arena per-game records gain `moves` and `actions_sha256` (a digest of every action of the game, in order) beside `pair`, `seat` and `result` (`ArenaResult.games`, and through it every benchmark `result.json`). Additive: readers that use the three old keys are unaffected. The reproduction check and the GPU determinism check compare whole records, so two runs that reach the same outcomes by other moves now differ.
- Seeded runs on a CUDA device enforce deterministic algorithms (`utils/seeding.enforce_deterministic_backend`, called by `training_civ6`, the benchmark and `calibrate_throughput`). A non-deterministic operation raises. CPU runs are unchanged.
- `scripts/calibrate_throughput.py` refuses an explicit GPU it cannot run (exit 2) instead of timing the CPU, and its JSON records the device the games ran on. Evidence `hardware.gpu_model` names the GPU used, not always GPU 0, also in merged shard envelopes. The trainer's evidence block now uses the benchmark's `hardware_summary`, so on Linux its `cpu_model` is the `/proc/cpuinfo` model name instead of the architecture string.
- Seeded Gumbel trajectories differ from 2.0.0 at every `(k, n)` except `(8, 24)` and `(16, 64)`, because the halving schedule now spends exactly the configured budget (see Fixed). `--mcts gumbel` honours `--num_simulations` (it silently used 16) unless `--gumbel_sims` is given.
- In-loop evaluation is decoupled from checkpointing: `--eval_interval` (default `--save_interval`, so an unflagged run evaluates and prices as before) and `--eval_games` (`0` turns it off, also under `--dry_run`). Each evaluation writes `eval_<iter>.json` beside the checkpoints.
- Deployed images (`Dockerfile.vertex`, `Dockerfile.inference`) move from NGC PyTorch 24.09 (Python 3.10, CUDA 12) to 26.10 (Python 3.12, CUDA 13.4, PyTorch 2.15 pre-release). Supersedes Dependabot #130. `pip install` is constrained to NGC's own torch build so a PyPI wheel cannot replace it.
- The Cloud Build `check-python-version` step fails the build below Python 3.11 again (it was report-only while the base shipped 3.10). Gated by `tests/regression/test_base_image_python_regression.py`.
- `scripts/local_muzero_launcher.py` is superseded by run cards and refuses unless `--allow-gcs`: despite its name it reads and writes models through GCS whenever credentials are present.
- Charter amendment A-1 (proposed; ratified by the merge that carries it): training runs locally on one workstation, the Vertex/GCP path is frozen and dormant (kept, not deleted, no parity claimed), and branching is dev -> qa -> main.

### Added — game rules kernel
- `alpha_zero/rules/` (slice GM-K1 of `kb/specs/20261119-game-mechanics-plan.md`): game rule sets as data. Frozen integer-only specs, a strict YAML loader (an unknown or duplicate key, a float, a boolean, a non-decimal integer, an anchor or a tag is an error), six named structural validation rules, queries, a declared-order index registry and hash-pinned built-ins, with `python -m alpha_zero.rules validate|hash`. `pace` (GM-K2) is a zero-game pacing model: tree costs and the science per turn that finishes the capstone at 60-70% of the game; `import-gameinfo` turns an export of the game's own GameInfo tables into a rule set and refuses to write inside the repository (civic tables are counted, not imported: schema version 1 has no civic tree). It ships one calibration draft, `science-v1-draft` (first-pass costs). **No environment uses it and no game rule changed**: the package is a leaf outside the release play path, the id `science-v1` stays reserved for a calibrated tree, and the rule-set log in `docs/GAME_RULES.md` is empty.

### Added — local runs
- **A run card rehearses before it claims its run directory.** `run_card` runs the pin, the preflight and the device check in a throwaway `runs/probe-<card_id>-<stamp>` directory first, exactly as `--probe` does, and claims `runs/<card_id>` only when that passes. A refused device or a failed preflight no longer uses up the `card_id`. `run.json` gains `rehearsal`, and `launched` (invocation names written before each child starts). A failure after the rehearsal passed still uses up the `card_id`; an interrupted rehearsal does not. The claim itself is one atomic `mkdir`, so two runs of one card cannot both take the directory.
- `run.json` and the pinned environment's marker record the torch wheel pip installed (`torch_wheel`: URL and sha256, read from `pip install --report`). It is a record only and is not part of the compared torch pin. A report that lists torch twice records nothing; a reused environment built before the record existed says so in the log.
- `alpha_zero/utils/atomic_io.py`: checkpoints (`Civ6Network.save`) and the benchmark's `result.json` are written through a temporary file, so a killed run leaves no torn file for the re-run comparison to trip on.
- A card that pins torch and names a CUDA device is refused when `nvidia-smi` cannot report the driver version: a re-run is compared under the same driver, so it has to be recorded.
- **The release verifier applies the "After a VOID" rule itself.** `reproduction compare --out` records both runs' identities and the digests it compared; `build_release_bundle.py --compare FILE` bundles it; `verify_release_evidence.py` recomputes the comparison, requires a record for every interrupted attempt, and reads a PASS as INCONCLUSIVE ("non-reproducing re-run") when the re-run differs or ran at another commit, device plan, torch wheel or driver. An attempt that started nothing may not be listed. A role's attempts are ordered by the `started_at` each `run.json` records and by nothing else: every listed attempt must record one, no two attempts of a role may record the same one, a role's non-VOID attempt must be the last of its role to start (so an interrupted attempt is always followed by its re-run), and an attempt that started after a non-reproducing re-run fails the bundle (section 7.1 requires a new registration first).
- Run cards can pin a torch build: `torch_spec` and `torch_index_url` install an exact torch from a named index before the wheel, and the pinned environment is keyed by that pin (`envs/<sha12>-t<hash>`), so a CPU environment for the same commit is never reused. A card can also name the GPU it expects at each ordinal (`gpus:`).
- `run_card` holds a card to the devices it names (`alpha_zero/local/devices.py`). It reads each invocation's device through that runner's own argument parser, so abbreviations (`--dev cuda:1`) and defaults are seen as the child will see them. It refuses a device that does not exist, a torch build with no kernels for the GPU's architecture, a CUDA operation that fails on the device (the preflight runs one per device), a GPU other than the one the card expects at that ordinal, and a torch other than the pinned one. A card that pins torch must name every invocation's device, so it cannot fall back to CPU. `run.json`'s `device_plan` records the pin, the device order, each GPU's name and architecture, and the cuDNN and NVIDIA driver versions; a failed child leaves its last log lines in `error_tail`.
- `run_card --probe` rehearses the pin, the preflight and the device check in a throwaway `runs/probe-<card_id>-<time>` directory, prints which GPU each invocation will use, launches nothing and leaves the card's single-use directory unclaimed.
- `alpha_zero/evaluation/reproduction.py` compares two run directories (checkpoints tensor by tensor, arena games, iteration records with timings excepted): `REPRODUCED`, `DIFFERS` or `NOTHING TO COMPARE`. `scripts/check_determinism.py` (run-card runner `determinism_check`) runs an A1-shaped job twice, each repeat in its own process, and compares the two.
- `python -m alpha_zero.evaluation.a1_protocol digest` prints the three digests a registration keeps equal and says which disagree; `make verify-registration` is the gate; `.claude/skills/a1-reregister` is the procedure. `calibrate --arena-throughput` costs arena games at the arena device's rate, and the ETA warns when a timing file came from another device.
- `tests/regression/test_cuda_determinism_regression.py`: a developer-side GPU check (two seeded trainings and two seeded arenas per visible GPU, and a checkpoint trained on one GPU judged on another, must repeat; fails when the installed torch is not the registered build). Skipped without CUDA; a skip is not a pass, and the registered gate is T0b's `determinism` invocation.
- **Data root and pinned runs:** `CIV6AZ_DATA_ROOT` (`alpha_zero/utils/data_root.py`) holds every run's output outside the repository. `alpha_zero/local/pinned_env.py` runs a card from a `git archive` of its SHA in a venv built from that SHA's wheel, and a preflight proves the child imports the pinned code.
- **Local isolation** (`alpha_zero/local/isolation.py`): `enter_local_mode` scrubs cloud variables, points `CLOUDSDK_CONFIG` at an empty directory, sets `CIV6AZ_SKIP_DOTENV`, and makes any GCS access raise `LocalModeViolation`.
- **Run cards** (`configs/run_cards/*.yaml`, `scripts/run_card.py`): every invocation is priced with its runner's own parser and the card refused over its cap before anything is created; then pinned, isolated, run, and recorded in `run.json` (environment variable names, never values). A run directory is single-use; an interrupted or resumed card is VOID, and a card refuses to start while any `MCTS_*` variable is set. Cards: `smoke`, `a1`, `a1r`, `t0b`.
- **Game-cap cost models** for every priced runner (`training_civ6`, the orchestrator CLI and the production launcher, the benchmark, and the `scripts/` runners), each with `--max_games` and `--approval_ref`.
- `scripts/calibrate_throughput.py` (self-play throughput harness) and `docs/evidence/windows_baseline_20261111/` (machine snapshot; no ETA claim).

### Changed — live bridge (search mode refused)
- **`python -m alpha_zero.civ6_local --mode civ6 --mcts` is refused** (slice GM-B5 of `kb/specs/20261119-game-mechanics-plan.md`): it exits 1 at start-up, before the bridge directory, the network or a connection is made, and names the gap (`GM-B5`) and what has to exist first (`GM-B6`, a translator from the search's actions to live commands). `--dry-run` with `--mcts` is refused the same way, and so is `CIV6AZ_LOCAL_USE_MCTS=1`; `--mode civ6` without it, and the `microciv` and `web` modes, are unchanged. The mode never worked: the search plays in the MicroCiv simulator (13 input channels, 376 actions) and was given the full-game network (84 channels), so it raised on every turn and the agent loop sent `END_TURN` each time. `tests/unit/test_bridge_search_mode_wiring.py` shows that with nothing mocked; the earlier tests mocked the search.
- `alpha_zero/bridge/microciv_proxy.py` stands a live state in for inside the search's simulator, using MicroCiv's existing rules only: melee and cavalry units are warriors, ranged and siege units archers, a settler a settler; mountains, water and ice are the simulator's impassable terrain; units with no stand-in (builders, ships, aircraft and others) are left out and counted in `BridgeMCTSEnv.proxy_stats`. Before, a settler could not found a city inside the search and a mountain could be walked over. `BridgeMCTSEnv.clone()` copies the simulator instead of seeding it again from the live state on every simulation. The simulator is built on the converter's board (new `_board_size` key in the converted state); it was built at the game's own map size, so on any map larger than the board it was mostly empty cells a unit could walk into. This does not make the search usable on a live game.

### Changed — live bridge (mod behaviour)
- **The mod exports research state and reports a blocked end of turn** (slice GM-B2 of `kb/specs/20261119-game-mechanics-plan.md`). State schema 2 (`schema_version`): researched techs and civics by type name, the current research and civic with cost, progress, turns left and boost (`research_status`, `civic_status`), each own city's buildings and districts, research choices as legal actions (`research_tech`, `research_civic`, with `item_names`), and the notification that blocks ending the turn (`end_turn_blocking`, `end_turn_blocking_message`). `player.current_research` is now a type name; it was a raw row index. Reinstall the mod (`python scripts/install_civ6_mod.py`) to get it.
- `end_turn` answers `END_TURN_BLOCKED` with the blocking type, and sends nothing to the game, while a notification blocks the turn (unless `UI.CanEndTurn()` says it can end). It answered "Turn ended" whatever the game did, after which the mod stopped listening for that turn; now it exports the state again and keeps listening. With no `UI.RequestAction` to call it fails instead of answering success. The success message is "End turn requested".
- `research_tech` and `research_civic` take a row index or a type name and ask the game the way its own choosers do: `UI.RequestPlayerOperation` with the row's hash and an exclusive insert mode. They fall back to the GameCore setter only when that request is unavailable (they called only the setter). An unknown tech or civic, one already researched, or one the game says cannot be chosen now is `INVALID_TARGET`.
- `alpha_zero/bridge/protocol.py` reads the new fields (all optional; a version 1 state parses as before): `GameStateData.schema_version`, `end_turn_blocking`, `ResearchStatus`, `PlayerData.research_status` / `civic_status`, `LegalAction.item_names`, `END_TURN_BLOCKED`. `BridgeAgentLoop` counts a blocked end of turn in `blocked_end_turns` (with `last_end_turn_blocker`) instead of `invalid_actions`. Nothing uses the new fields yet: the encoder's tech and civic slots and the action mask are GM-B3.
- **Not run in a real game.** The game calls were read from the game's own UI Lua as redistributed in [CQUI Community Edition](https://github.com/Azurency/CQUI_Community-Edition) and from [civ6-mcp](https://github.com/lmwilki/civ6-mcp) (MIT); the tests execute the mod's Lua against a hand-written stand-in. `docs/LIVE_CIV6.md` has the live checklist.

### Added — live bridge (the game's rule tables)
- **The game's own technology, civic, building and unit tables can be captured from a running game** (slice GM-B4 of `kb/specs/20261119-game-mechanics-plan.md`). The mod (`GameInfoExporter.lua`) writes them once per game load: identifiers and whole numbers only, in exactly the format `python -m alpha_zero.rules import-gameinfo` reads, to `gameinfo.json` or as `AZ_GAMEINFO` lines in `Lua.log`. `ENABLE_GAMEINFO_EXPORT = false` turns it off. Reinstall the mod to get it.
- `python -m alpha_zero.bridge.gameinfo_capture --from-log PATH/Lua.log` (or `--from-file`) checks the snapshot with the importer's own rules and files it under `<CIV6AZ_DATA_ROOT>/gameinfo/`. It refuses a path inside the repository (symbolic links followed), a missing data root, an existing file, a snapshot that lacks one of the six tables, and a log whose newest snapshot is unfinished (`--allow-earlier` files the last complete one). Unfinished includes an export that could read no table (every attempt starts with an `AZ_GAMEINFO_BEGIN` line) and one with a line missing (the closing line carries a checksum of the whole text, so pieces of two exports are never joined). The snapshot is the user's own game data and is never committed.
- With the rule set the importer writes from it, and `CIV6AZ_BRIDGE_RULESET` / `CIV6AZ_BRIDGE_GAMEINFO`, the bridge has slots for the real technology and civic trees. Not run in a real game: the column names are unverified against the current game.

### Added — live bridge (research wiring)
- **The agent can choose research, and the encoder can see it** (slice GM-B3 of `kb/specs/20261119-game-mechanics-plan.md`). `alpha_zero/bridge/tech_registry.py` gives each technology and civic a slot: a technology's slot is its position in a game rule set (`alpha_zero.rules`), a civic's its row in a GameInfo export's `Civics` table. `CIV6AZ_BRIDGE_RULESET` (a built-in id or a rule-set file) and `CIV6AZ_BRIDGE_GAMEINFO` configure it; a rule set that is named and cannot be loaded stops the start-up.
- `StateConverter` emits researched techs and civics as slot numbers when a registry is configured, so the full-game encoder's technology and civic positions are no longer always zero. Without one the output is unchanged; that is counted and warned about once (`research_stats`).
- `ActionConverter` puts the mod's research choices in the action mask and accepts a research action only when it was offered (research used to be assumed legal and never offered). With a registry the command names the technology by the game's type name; without one the action is the game's own row index. `LuaCommand.item_id` may be a string for that.
- Each converter logs its mode at start-up (the rule set, the start of its fingerprint, the slot counts, or "no research registry"); the action converter refuses a state whose research was numbered by a different registry; the first lost item is warned about by name; `research_registry=False` builds a converter with no registry without asking the environment.
- Not run in a real game. No network has been trained with these slots, and the action space has fewer research actions (73 technologies, 56 civics) than the current game has; what does not fit is counted, not dropped silently. With the small built-in rule set the registry mode offers almost no research, so it is for a network trained with that rule set, not for a random-weights session.

### Added — live bridge
- `alpha_zero/bridge/command_policy.py` and `alpha_zero/bridge/policy_factory.py` (GM-B6b): the agent loop can run a policy that answers with a command. It hands the search the turn's ledger as a veto and a seed per decision, sends the answer through the ordinary path, checks it against what the game offered in that state (`bridge/offers.py`), and counts a search that names nothing or raises (`search_decisions`, `search_fallbacks`, `search_failures`) instead of letting it pass as an `end_turn`. A research or production choice the simulator cannot express is answered by the first offered command that may still be sent. `build_search_policy` builds the simulator-shaped network from the board and horizon a checkpoint records and refuses one with no recorded horizon. The two policy builders moved out of `civ6_local.py` (old names kept). Proven end to end against the stand-in game with an untrained network; `civ6_local --mode civ6 --mcts` is still refused, and nothing has run in a real game.
- `alpha_zero/bridge/search_translator.py` and `Civ6MctsPolicy.select_command` (GM-B6a): the live search's answer, an action of the MicroCiv simulator, is turned into a command the game offered. The search's root is restricted to actions that translate, and it acts on its own halving winner. `civ6_local --mode civ6 --mcts` is still refused; the agent loop is not wired to this yet (GM-B6b). Known limit: with the mod's default settings no other player's units are exported, so the search plans on a board with nobody else on it.

### Fixed
- **Live Civilization VI mod & bridge parity (2026-11-21 live session against Steam Civ 6):**
  - `mod/AlphaZeroAI/Scripts/JsonEncoder.lua`: replaced 32-bit C `long` `%d` integer truncation under Windows Win64 LLP64 with `%.0f` (plus normalized `-0.0` -> `"0"`), preventing corrupted large `Hash` values above `2^31 - 1`.
  - `mod/AlphaZeroAI/Scripts/ActionExecutor.lua`: removed the `UI.CanEndTurn()` override in `executeEndTurn` so `NotificationManager` / `GetEndTurnBlocker` is the sole end-turn blocking authority (fixing `LF-H1`, where `ACTION_ENDTURN` during an active blocker deactivated `TURN_ACTIVE` without advancing turns), added two-step `CanProduce(hash, true)` + `CanProduce(hash, false, true)` validation to reject unresearched buildings, and fixed the `(the game could not be asked)` refusal check + debug logging when `(hash, false, true)` returns `nil`.
  - `mod/AlphaZeroAI/Scripts/StateExporter.lua`: added `typeNameByHash()` / `getCurrentProductionName()` fallback to `GetCurrentProductionTypeHash()` when `CurrentlyBuilding()` returns `nil` (plus `Log.Debug` traces), and added `resolveYieldIndex()` / `readPlotYield()` supporting live `YieldTypes` short keys (`FOOD`..`FAITH`) and `GameInfo.Yields` fallback even when `YieldTypes` is `nil`.
  - `mod/AlphaZeroAI/Scripts/Main.lua`: fixed successful `AZ_ACK` construction so `error_code` and `error_message` are omitted on success instead of leaking a prior field.
  - Regenerated `mod/AlphaZeroAI/Scripts/AlphaZeroMain.lua` and re-installed with SHA-256 verification.
- **Windows portability & logging fixes (`alpha_zero/bridge/`, `alpha_zero/civ6_local.py`, `tests/`):**
  - `alpha_zero/bridge/gameinfo_capture.py`: excluded `%` from `_SHELL_PLAIN` and single-quoted `$`/`%`/backtick paths on Windows in `_for_a_shell(PurePath)`.
  - `alpha_zero/bridge/log_tailer.py`: replaced chained comparison with explicit `backlog is not None` narrowing (`mypy` clean) and lowered `except_pass_handlers` (`18 -> 17`).
  - `alpha_zero/civ6_local.py`: fixed `setup_logging()` to explicitly update root logger level so subsequent `config.log_level` settings take effect, and corrected the `--bridge-ipc-dir` help text default.
  - `tests/unit/test_bridge_gameinfo_capture{,_review,_review2,_review3}.py`: fixed all 28 Windows path/symlink/binary-newline test portability issues (`.as_posix()`, NTFS junction fallback on `WinError 1314`, binary writes, `PurePosixPath`).

### Fixed — live bridge
- The turn ledger tells apart diplomacy and citizen commands that differ only in their operands, reopens only the idle city on a production blocker, and does not count a fallback `end_turn` that never went out as blocked.
- **The agent loop remembers what the game did with this turn's commands (GM-B7c-2, `alpha_zero/bridge/turn_ledger.py`).** A refused command is not sent again in the same game turn; research and each city's production are chosen once per turn (the game never offers the item in progress, so a deterministic policy changed its mind after every choice); a choice the converter rejects is re-selected instead of ending the turn; a blocked `end_turn` is not chosen again while something else is offered; past 100 commands in a turn only `end_turn` is sent; a turn that can neither be ended nor unblocked is a declared stall (exit code 3, or `CIV6AZ_AGENT_ON_STALL=wait`). New `CIV6AZ_AGENT_MAX_GAME_TURNS` stops after N game turns; `CIV6AZ_AGENT_MAX_TURNS` still counts loop steps. The loop's settings moved to `alpha_zero/bridge/agent_loop_config.py` (re-exported).
- **The socket transport no longer loses states (GM-B7c-1).** `LogTailer.wait_for_state` cleared its event before waiting, so a state read in the same batch of log lines as the ack before it was discarded: after most commands the agent waited its full 30 seconds and the mod, which stops listening 30 seconds after the last command, gave the turn up. States now carry a sequence number and the newest unread one is handed out at once. A start in the middle of a turn uses the state already in `Lua.log` once a heartbeat shows the mod is listening. Unread acks are bounded. A second lead on the live turn-cycle stall; not yet confirmed in a real game.
- A state the mod sends in pieces no longer loses text at the cuts: a non-ASCII character split across two pieces came out as two replacement characters (each log line was decoded by itself), and a space at the edge of a piece was stripped. The tailer keeps the raw bytes until the pieces are joined.
- A relaunched game (a truncated `Lua.log`) no longer leaves the previous game's last state and heartbeat readable; a start between the pieces of a state completes that state instead of losing it.
- New `scripts/live_command_check.py`: send one command to a running game and print the mod's answer and what the next state shows (`alpha_zero/bridge/state_diff.py`).
- A production row offered as text (`"5"`) is the row 5 however the offer was built: an offer constructed directly kept the text, and the command then carried a string the mod took for a type name and refused (`production_slots.py`).
- The mod no longer depends on the game raising event batches to make progress: it polled only on `GameCoreEventPublishComplete`, so in a game that had gone idle the wait before the next state never ended and no further command was read. It now also counts frames (`ContextPtr:SetUpdate`); the state after a command is exported after two event batches or, at the latest, after `STATE_EXPORT_MAX_FRAMES` (30) frames.
- The mod's JSON encoder broke non-ASCII text on Windows: its control-character class (`%c`) asks the C library, and the Windows C runtime answers "control" for bytes at and above 0x80, so each such byte became `\u00XX`. The range is now written out (bytes 0 to 31 and 127). Found on the maintainer's Windows machine; on Linux the same test passed.
- GameInfo capture and export, nine findings from the review of PRs #152 and #153 (all in code not yet run in a real game). Capture (`alpha_zero/bridge/gameinfo_capture.py`): a snapshot with a duplicate key or a number too long to read is refused with one line instead of being collapsed or crashing (new strict reader `alpha_zero.rules.gameinfo.loads`); civic names are checked with the research registry's own rule before filing (`tech_registry.civic_ids`, `civic_types_of`); a half-written last log line counts as an unfinished snapshot, so `--allow-earlier` still works; the printed follow-up commands quote a path with spaces. Mod: a table with a row or value it cannot export fails whole instead of losing the row or value silently; with file access a failed attempt overwrites the old `gameinfo.json` with a marker the capture refuses (a delete could fail without a word), and `AlphaZeroFileIO.Delete` reports a file that is still there; overriding a file name or the directory moves that file's path (`AlphaZeroConfig.ApplyOverrides`, all six files). Search stand-in (`bridge/microciv_proxy.py`): battering rams and siege towers are left out and counted, not entered as archers.
- **With two players and the agent not game player 0, the agent saw its own units as the enemy's and could only end the turn.** `StateConverter` numbers the agent's own units 0 whatever its player id in the game, but reported the acting player (`current_player`) as that game id. The encoder, the action mask and the search simulator all pick "own" units by comparing the two, so with the agent as game player 1 the own and enemy channels were swapped and no unit or city action was in the mask (ending the turn, and research the game offered, still were). `current_player` now uses the same numbering; `_player_id` still carries the game id. Found by a test, not in a live session (a single-player game normally seats the human as player 0).
- **The mod's JSON encoder wrote most ASCII as `\u00XX` and broke on quotes and newlines.** Its control-character pass used a pattern with `\x` escapes, which Lua 5.1 does not have, so the pattern matched most letters, every digit and the underscore. Every message was valid JSON but about four times as long (the stand-in's state: 20,319 characters, now 5,074), which means four times the `Lua.log` lines to print and reassemble. The same pass re-escaped the backslash written for a quote or a newline, so a string containing a quote produced invalid JSON and a newline came back as the two characters `\n`. One pass now escapes the quote, the backslash and the control characters. Found while testing the GameInfo snapshot.
- **On the socket transport, every acknowledged command was followed by a second `end_turn`.** `LiveBridge` returns the acknowledgement as a dict; `BridgeAgentLoop` read `ack.success` on it, the `AttributeError` was caught by the step's catch-all, and that sends a fallback `end_turn`. The loop now accepts either shape. Found by review and shown by a test, not in a live session.
- A failed diplomacy call reports its error ("Diplomacy action DECLARE_WAR failed: ...") instead of "No diplomacy API available", and the heartbeat interval is read from `HEARTBEAT_INTERVAL` instead of being fixed at one second. Both had been lost when the bundle was edited by hand (`openspec/changes/archive/2026-11-20-add-bridge-research-parity/bundle-drift.md`). An interval that is not a positive number falls back to one second.

### Added — Lua test harness
- The Civ6 mod's Lua is executed by tests for the first time (slice GM-B1 of `kb/specs/20261119-game-mechanics-plan.md`): `tests/fixtures/lua_harness.py` loads the mod's bundle into a locked-down Lua 5.1 runtime (`lupa`, new test-only extra `lua`) over a hand-written stand-in for the game's globals, and `tests/unit/test_lua_harness.py` pins what the exporter writes and how commands answer today, known gaps included. CI's test job installs the extra and fails on a missing `lupa` instead of skipping, and so does `make verify` (`make install-lua`). The runtime is locked down before the mod loads, including Lua 5.1's `module()`, which could otherwise hand a removed library back. No mod or package code changed.

### Added — branching and release
- **Branch Direction** (`scripts/check_branch_direction.py`, `.github/workflows/branch-policy.yml`): judges every PR into `dev`, `qa` or `main` by git ancestry. An accident net, not a control.
- **Rulesets** (`.github/rulesets/*.json`) and the maintainer scripts `scripts/maintainer/branch_cutover.sh`, `merge_backmerge.sh` and `tag_release.py`. Nothing is enforced until the maintainer runs the cut-over and provisions the `civ6az-agent` identity.
- **Release gates** in `release.yml`: `verify-tag` (the version matches `pyproject.toml`; an rc descends from `qa` and a final from `main`; after the highest rc only `docs/evidence/**` may change) and `wait-for-ci`. `scripts/release_version.py` stamps an rc's PEP 440 version into the build copy only.
- **Release Evidence** (`scripts/verify_release_evidence.py`, `.github/workflows/release-evidence.yml`, pull requests only): recomputes every count, interval, hull and verdict from per-game records, re-hashes every component, binds each run to the commands section 7.1 registers at its commit, caps each run at 1,000 games without its own `approval_ref`, and refuses evidence staler than the highest rc on `scripts/release_play_path.txt`. `tests/scripts/test_release_play_path_closure.py` derives the play path from the A1 import closure. `scripts/build_release_bundle.py` builds the bundle from run directories and verifies it before writing.
- **Role subagents:** eight SDLC roles in `.claude/agents/sdlc-*.md`, the `readonly_shell_guard.sh` and `tests_only_write_guard.sh` hooks, and `scripts/validate_claude_agents.py` in the governance gates.
- The PreToolUse guard covers Bash and PowerShell (wrappers unwrapped), protects `dev`, `qa`, `main` and the default branch, denies tag creation and write-capable `gh` calls, and asks on `--approval_ref`, `--preset production` and unknown runners. An accident net, not a control.

### Added — live bridge
- The live search does not count killing what it can see as winning the game (GM-B8b): its simulator holds only what the player sees, so the acting player never wins there by elimination, nor at the turn limit unless an enemy city is in sight; with nothing left of its own it has lost, also after a mutual kill. Each decision records what of the other players was seeded and how many lines of play had a win taken back. `civ6_local --mode civ6 --mcts` is still refused.
- The mod can export what the player currently sees of other players (GM-B8a), behind `OBSERVE_ALL_PLAYERS`, **off by default until seen in a real game**: a unit only when the game reports its tile and the unit visible, a city only while its tile is visible now, and for each owner what it is (`other_players`: `kind`, `at_war`, `met`). Players are found the way the game's UI finds them (`Game.GetPlayers{Alive = true}`), so barbarians and city-states are included. New `alpha_zero/bridge/other_players.py`: only hostile owners (at war, barbarian, free city) go on the agent's enemy side; the rest are left out and counted.
- `scripts/build_lua_bundle.py` generates `mod/AlphaZeroAI/Scripts/AlphaZeroMain.lua`, the one Lua file the game loads, from the module files beside it (slice GM-B0 of `kb/specs/20261119-game-mechanics-plan.md`); `--check` fails when the committed bundle is out of date. The bundle had been edited by hand and three module files had drifted from it, so editing a module changed nothing in the game. The module files were made equal to the bundle: **the bundle is byte-identical and no live behaviour changed**. What the module files lost is recorded in `openspec/changes/archive/2026-11-20-add-bridge-research-parity/bundle-drift.md`.

### Added — evaluation
- **Benchmark evidence producer** (`alpha_zero/evaluation/benchmark.py`, `scripts/benchmark_suite.py`): schema 2 envelope with per-game `{pair, seat, result}` records, the iid and pair-clustered intervals and their hull at 95% and 99%, `--candidate`, `--opponent-checkpoint`, `--shard`/`--merge`; `result.json` is never overwritten.
- **A1 registration:** `docs/EVALUATION.md` section 7.1 pre-registers the first post-fix learning run (A1, seed 20261111) and its replication (A1-R, seed 20261112), frozen by a sha256 with a registration log. `alpha_zero/evaluation/a1_protocol.py` holds the hash, the hull-based positive-control calibration and `compute_verdict` (the one implementation of the verdict table); `a1_registration.py` reads the registered commands; the A1 and A1-R cards are priced at 980 games each.
- **T0b:** `configs/run_cards/t0b.yaml` (the A1 wall-clock calibration plus heuristic vs random at seeds 1001-1003 x 200 games) and `python -m alpha_zero.evaluation.a1_protocol calibrate`, which prints the reference, P(40) with its 95% interval, P(60), the 40/60 branch and the exact section 7.1 slot text.
- **Checkpoint provenance:** checkpoints carry primitive metadata (`board_size`, `max_turns`, `num_players`, search settings, `bootstrap`, `seed`, `git_sha`, `env_version`) that loads under `weights_only=True`; a `max_turns` mismatch raises `HorizonMismatch`; `--bootstrap {simple_mcts,none}`; `checkpoint_0.pt` is written before training.
- **Diagnostics:** prequential value metrics, target sharpness and invalid-action counts per iteration in `<checkpoint_dir>/iterations.jsonl`, stamped with the run's identity (`training/run_record.py`); recorded, never gated.
- Search flags on `training_civ6`: `--gumbel_k`, `--gumbel_sims`, `--c_scale`, `--policy_target`, `--greedy_threshold`.
- `scripts/check_learning_trend.py` (descriptive only), `scripts/probe_target_sharpness.py` (0 games) with its evidence, and the LF-A5/A12 and LF-A17 memos.

### Fixed
- **Cloud self-play search seed threading (`alpha_zero/cloud/gcp/selfplay_worker.py`):** `run_selfplay` seeded `create_game_env` but omitted `"seed"` from `mcts_kwargs`, leaving `GumbelMCTS._rng` unseeded and breaking `tests/unit/test_selfplay_seed_threading.py::test_same_seed_reproduces_the_same_games`. Added `_apply_search_seed` (`derive_seed(seed, SeedStream.SELF_PLAY_SEARCH, game_idx)`) in `run_selfplay`, added optional `seed: int | None = None` to `run_muzero_selfplay`, and extracted shared DRY `_sign_rewards` and `_cleanup_after_game` helpers across the worker paths (off the release play path; keeping `coverage_omitted_lines` at `66,849 <= 66,858`). A seeded run now also turns the deterministic CUDA backend on itself (`enforce_deterministic_backend`, a no-op on CPU), so `seed=` alone is enough on a GPU. **The guarantee covers `gameplay_preset="default"` only:** the `enhanced` preset's clones and combat draw from generators no seed reaches (`envs/microciv_enhanced.py`, `gameplay/combat.py`, both on the release play path and unchanged here), and a seeded run on another preset logs a warning saying so.
- **Windows subprocess environment in seeding test (`tests/unit/test_seeding.py`):** inherit `os.environ` alongside `PYTHONHASHSEED` so cross-process `derive_seed` verification does not fail without `SYSTEMROOT` on Windows.
- **`RAGClient` native panic boundary (`alpha_zero/utils/rag_client.py`):** degrade gracefully on PyO3/ChromaDB native `BaseException` panics (`_call_safely`) while preserving `_FATAL_BASE_EXCEPTIONS` (`KeyboardInterrupt`, `SystemExit`, `GeneratorExit`).
- **Move mask:** a move onto a tile occupied by a unit is no longer marked legal; the mask now agrees with the executor, which rejected it and zeroed the unit's moves.
- **Gumbel budget:** one sequential-halving schedule (`gumbel_ops.halving_schedule`) for the sequential, batch and MuZero searches spends exactly the configured `n` whenever two or more moves are legal, and nothing on a forced move. Before, `(16, 64)` spent 40 with 5 legal moves and the batch search's spend depended on its neighbours.
- **Batch Gumbel search:** survivors are ranked with the mover-relative sign; halving steps every tree one simulation per batch (it re-evaluated one unexpanded leaf per root action); it returns the completed-Q policy target. A single-environment batch search is now exactly `GumbelMCTS`, gated on seeded MicroCiv positions.
- **MuZero Gumbel path:** root Q includes the edge reward (a game ending on that edge valued every action 0), and the policy target is the shared completed-Q target instead of a one-hot that Gumbel noise could make a losing move.
- Checkpoint `git_sha` resolves in worktrees and pinned runs (`CIV6AZ_GIT_SHA`).
- `tag_release` refuses while CI is pending, failed or missing; pushes to protected branches get their own CI concurrency group; `merge_backmerge.sh` strips CR from `gh` output.
- `run_sweep.py` prices MuZero trials with the MuZero runner's own parser.

### Security
- **Fail-closed GCS under local mode:** `GCSStorageBackend` and `cloud/gcp/storage.py` check local mode at construction and on every lazy client and bucket access, so a backend built before `enter_local_mode` cannot reach GCS.
- The live GCS test module needs `CIV6AZ_LIVE_GCS_TESTS=1`; the test session scrubs bucket and project variables.
- Loopback-only defaults for the web UI and the inference server (see Changed (BREAKING)).
- The role-subagent guards deny an empty or multi-document hook payload rather than allow it.

### Known limitations
- **Formal single-use run-card execution on T0b/A1 has not run yet.** Live dual-GPU execution (`cuda:0` RTX 5060 Ti + `cuda:1` RTX 5060, `torch 2.11.0+cu128`) and Windows governance, regression, and GPU E2E suites have been verified directly (`scripts/check_determinism.py` -> `REPRODUCED`), while the formal single-use `scripts/run_card.py` T0b rehearsal/execution and A1/A1-R runs remain open. GPU reproduction is scoped to one commit, torch wheel, NVIDIA driver and GPU per ordinal.
- After a non-reproducing re-run, section 7.1 requires a new registration and a bundle that lists both attempts. The release verifier does not model that bundle yet.
- **No tech tree, research or science yield exists in the MicroCiv training environment** (`gameplay/`), although earlier documents claimed one. Under `kb/specs/20261119-game-mechanics-plan.md`, the leaf rules kernel (`alpha_zero/rules/`, GM-K1/K2) and Lua bundle / `lupa` harness / schema-2 exporter / research wiring / GameInfo snapshot / `--mcts` refusal (`alpha_zero/bridge/`, GM-B0..GM-B5) have landed **off the release play path**; no training environment uses `alpha_zero/rules/` yet, GM-B2..B5 have not run in a real Civilization VI session (`--mode civ6 --mcts` stays refused pending the `GM-B6` live command translator), and `selfplay_worker.py`'s standalone CLI (`parse_args`) does not yet expose `--seed`.
- The reproduction record's checkpoint digests are not anchored to anything in a release bundle, because checkpoints are too large to bundle; its arena and iteration digests are checked against the bundled files.
- **MuZero search is not two-player sign-correct** (known defect, CLAUDE.md section 5.3; the fix is confirm-first): its backup sums mover-relative rewards with no sign flip, and its value targets use a third frame. A1 does not use MuZero. The alternating forced-win case is a strict `xfail`.
- The branch model, rulesets and agent identity are not enforced until the maintainer's cut-over; until then the guard is the only barrier, and it is an accident net.
- Section 7.1's "pending T0b" slots are open, so neither A1 card can run yet.

## [2.0.0] — 2026-11-10 — Public release: honest surface, corrected search, measured evaluation

The first tagged release. It is a major version because four changes below break
out-of-repo callers. The dated narrative behind every bullet (880 lines) is archived
in [`docs/archive/changelog-2.0.0-detail.md`](docs/archive/changelog-2.0.0-detail.md).

### Changed (BREAKING)
- Checkpoints load safely by default (`weights_only=True`); unsafe loading is an explicit opt-in (`CIV6AZ_ALLOW_UNSAFE_CHECKPOINT`).
- `action_space_size` defaults derive from the environment (376 for MicroCiv); the stale 381/356 literals are gone.
- W&B compatibility surfaces removed; MLflow is the only tracker. `run_sweep.py` runs on Optuna.
- 44 dead modules (21,903 lines) deleted by import-graph audit; `setup.py`, the per-role Dockerfiles and `docker-compose.yml` with them.

### Fixed — the search
- One sign-correct value backup for every MCTS variant (`core/mcts/backup.py`): the perspective flips only where the acting player changes. Gumbel, Simple and the batch path had plain negamax while 71% of MicroCiv steps keep the same player. Gated by a forced-win oracle over a same-player environment.
- Gumbel's policy target is the completed-Q distribution (Danihelka et al.), not a one-hot; `policy_target` and `greedy_threshold` are config fields. Known deviations from the paper are documented in `gumbel_ops`.
- Seeds derive from a stream name (`utils/seeding.derive_seed`) and self-play varies by iteration; a seeded run no longer replays the same games.
- Self-play value targets in the cloud worker are signed per position from the absolute winner.
- `--resume_from` on `training_civ6.py`; `DryRunProfile` bounds the smoke test (16 s, not 3 h 33 m).

### Added — evaluation and evidence
- `evaluation/scoring.py` is the single source for score rate, ternary intervals, minimum detectable effect and the promotion decision; `evaluation/promotion.py` registers swappable policies and now reports **feasibility** (the Elo the configured gate demands at the configured game count).
- `docs/EVALUATION.md`: vocabulary, power table (recomputed by a test), promotion arithmetic, benchmark protocol, seeding contract, the pre-registered first post-fix run.
- Evidence-artifact contract (`docs/evidence/SCHEMA.md`, index, `search_epoch` label) with a regression gate; every committed artifact is labelled pre-fix and its report carries a superseded banner. The encoder A/B result is marked superseded (pre-fix search, 280/800 seed overlap).
- Benchmark protocol over the promotion judge's own arena function; `run_arena` seeds the search and plays each map from both seats; `--mcts` on `training_civ6.py`.
- Draw-aware metrics (`score_rate`, `draw_rate`) beside every logged win rate, with an AST gate against new draw-blind sites.

### Added — gates and governance
- Suite-wiring, debt-ratchet, coverage-floor, workflow-pinning, repo-hygiene, public-readiness, evidence-contract and doc-sync (D4b claims, D6′ governance links, D8 index completeness, D9 roadmap issues) regression gates, each with a negative control.
- OpenSpec governance (`openspec/`), four stdlib validators, secret scanning with gitleaks, agent-persona validation, `make verify` as the single local definition of CI.
- 2026 standards audit (`docs/audits/2026-09-04-standards-audit.md`) and the public-release panel review (`docs/audits/2026-11-10-public-release-review.md`).

### Added — public surface
- `CITATION.cff`, `GOVERNANCE.md`, `.editorconfig`, `.python-version`, `py.typed`; PEP 621 metadata (licence expression, authors, URLs, classifiers); `eval` left out of the `all` extra (git URL).
- README rewritten for engineers building or auditing a self-play system, with a project-status table that separates delivered from validated and one real Hub link; `docs/README.md` index with Diátaxis labels; `docs/LIVE_CIV6.md` for the demo-grade bridge; ROADMAP validation column and Now / Next / Later.

### Security
- Every workflow action pinned to a commit SHA; `persist-credentials: false` on every checkout; a checksum on the gitleaks download; non-blocking bandit (baselined), zizmor, dependency review, pip-audit, CodeQL and Scorecard workflows; the Spaces deploy no longer fires on a branch push; `release.yml` builds and checksums artifacts and refuses a tag that does not match the version.
- Personal email, cloud project number and service-account address removed from the tree; bucket names are no longer code defaults (the inference server fails closed instead of falling back to random weights); deployment configs read the project from the environment.
- The push guard resolves the real default branch; a guard that cannot parse its input denies.
- Still open and tracked: rotation of a W&B key present in git history (see `docs/runbooks/secret-scanning.md`), `allUsers` IAM bindings on deployed services.

### Removed
- Atari replays and demo, the project-template scaffold's code, the duplicate root `interfaces/` package, the orphan root `Dockerfile`, a personal MCP config, the W&B dashboard JSON, a generated Lua path file; root runners moved to `scripts/`, Rust stubs to `experimental/`.

### Known limitations
- No committed artifact shows learning on the corrected search; the deployed promotion default cannot promote at the measured 73.5% draw rate; the deployed self-play worker is unseeded; the completed-Q target deviates from the paper in four documented ways. All tracked under milestone v2.1.

## [1.8.0] — 2026-07-12 — Live Civilization VI Bridge (Headless Socket Transport)

> **Version note:** Bumped from `1.6.0` to `1.8.0`. This release delivers the headline feature of the `v1.8.x` branch lineage: live, fully headless Civilization VI gameplay end-to-end. Previously the file-based bridge (`commands.json`) plus the FireTuner GUI relay panel never actually delivered a command to the game — the Civ6 Lua sandbox has no `io` library, so the mod can only receive commands via the in-game `ExposedMembers` global that an external tuner client must set. State always flowed out (via `Lua.log`), but commands never reached the mod. This release fixes that.

### Added — Headless FireTuner Socket Transport

- **`alpha_zero/bridge/tuner_socket_bridge.py`** (NEW module) — `FireTunerClient` speaks the reverse-engineered Firaxis FireTuner TCP protocol (the game listens on `127.0.0.1:4318`). It discovers the `GameCore_Tuner` Lua state and executes `ExposedMembers.AlphaZeroCommand = <json>` directly against it — no GUI, no `.ltp` panel, no `commands.json` hop.
- **`SocketTunerBridge`** — an async drop-in replacement for `TunerBridge` implementing the same `start`/`stop`/`send_command`/`stats` surface, so callers don't need to branch on transport.
- **Transport selection**: `BridgeConfig.command_transport` (`"file"` default | `"socket"`), plus env vars `CIV6_BRIDGE_TRANSPORT`, `CIV6_BRIDGE_TUNER_HOST`, `CIV6_BRIDGE_TUNER_PORT`.
- **`CIV6_BRIDGE_KICK_START`** — forces one `END_TURN` to un-stall an idle game at bridge startup.
- **Tests**: `tests/unit/test_tuner_socket_bridge.py` — 25 new unit tests against an in-process mock tuner TCP server.

### Fixed — Encoder/Network Channel Bug

- **`agent_loop._build_observation`** — a batch-slice bug collapsed the 84-channel observation to 1 channel, and the bridge network defaulted to 13 channels, so the live agent silently fell back to `END_TURN` every turn regardless of policy output. Fixed so the agent runs its actual trained policy (`policy_logits` over the demo action space).
- **Test**: `tests/unit/test_civ6_bridge_encoding.py`.

### Fixed — Bridge Hardening (debt burn-down, ~80 new coverage tests)

- **City-production legality hashing**: fixed a bug where production actions could never validate (hash mismatch prevented all city-production commands from being marked legal).
- **Protocol fields wired through**: `item_types`, `gold_per_turn`, and a `winner_id` sentinel now flow end-to-end through the bridge protocol.
- **`LiveBridge`** now honors `poll_interval_ms` instead of a hardcoded poll cadence.
- **`log_tailer`**: ack `msg_id` validation added, so stale/duplicate acks are no longer mistaken for the current command's response.
- **Configurable Civ6 log path**: `--civ6-log-path` CLI flag / `CIV6AZ_LOCAL_LOG_PATH` env var for locating `Lua.log`.
- **`alpha_zero/bridge/utils.py`** — new shared `parse_bool_env` and msg-id helpers, deduplicated across bridge modules.
- **Coverage**: bridge modules now at roughly 95-100% line coverage.

### Added — OneDrive-Safe Mod Installer

- **`scripts/install_civ6_mod.py`** — falls back to a SHA256-verified in-place overwrite when `shutil.rmtree` hits a OneDrive file lock (`WinError 5`), instead of failing the install outright.
- **Test**: `tests/scripts/test_install_civ6_mod.py`.

### Verified Live (2026-07-12)

- 4 autonomous turns delivered and acknowledged over the socket: `'Command received via ExposedMembers'` -> `'Executing: END_TURN'` -> `AZ_ACK`.
- State decodes correctly every turn — zero regressions of the earlier "missing width" bug.

### Known Limitations

- **Turn-cycle stall**: after a few automated end-turns, the turn cycle can stall between turns (local player `TURN_ACTIVE=false`, no popup). This is a Civ6 UI-automation limbo, not a bridge defect. Needs either a fresh game to retry (now that real moves are being made) or mod-side end-turn robustness.
- **`LiveBridge.next_msg_id` overflow**: uses `int(time.time()*1000)`, which gets truncated to int32 in the ack (`-2147483648`). Cosmetic, but worth fixing.
- **Sustained real-move demo**: still needs a fresh single-player game — the socket transport path is proven and the agent now runs its actual policy, but a long, uninterrupted real-move session hasn't been demonstrated yet.

### Changed

- **Version**: `1.6.0` -> `1.8.0` (live bridge is the headline feature; matches the `v1.8.x` branch lineage).

### Test Suite

- Full canonical suite: ~11,800 passing on Linux CI.
- `ruff` clean on the bridge surface; the new `tuner_socket_bridge.py` module is mypy-clean (repo has pre-existing mypy debt in unrelated files).
- Windows-only local deselect list: 5 files (SIGALRM unavailable) plus `test_agent_tools` (pre-existing symbol-scan hang) — all pass on Linux CI.

## [1.7.0] — 2026-06-20 — Full-Civ6 Local Gameplay & LLM Eval Gate

> Reconstructed from git history — this release was shipped between 1.6.0 and
> 1.8.0 but had no dedicated changelog section (no git tags exist).

### Added

- **Full-Civ6 local gameplay**: `BridgeAgentLoop` wires the trained agent to
  Civilization VI through the file-based bridge, with a `Civ6MctsPolicy` driving
  a `GumbelMCTS` over a snapshot-seeded `BridgeMCTSEnv`.
- **LLM eval gate**: integration of `langfuse-eval-harness` to evaluate the
  `StrategyAdvisor` structured output (`make eval-llm`, `configs/eval/`), gating
  both the `analyze` and `report` advisor modes.
- **BridgeEvalHarness** MLflow telemetry hooks and the `install_civ6_mod.py`
  mod installer.

## [1.6.0] — 2026-05-21 — MLflow Monitoring & Evaluation Analytics

> **Version note:** Bumped from `1.4.0` to `1.6.0` after merging this branch with `origin/main`, which had independently released `1.5.0` (Sprint 5 type safety) on top of an earlier `1.4.0` (Sprint 4). The MLflow monitoring layer is the largest behavioural change of this release line, so it owns the minor bump.

### Added — MLflow Monitoring & Evaluation Analytics (PR #78 + PR #79 combined)

#### New Scripts (`scripts/`)

- **`scripts/analyse_training_run.py`** — Analyses policy loss trend and value head stability by reading MLflow metrics; produces per-run diagnostic summaries and trend plots.
- **`scripts/post_run_evaluation.py`** — Post-run ELO tournament + baseline evaluation (random / heuristic agents) with results logged to MLflow; wraps the model in `Civ6MCTS` and calls `evaluate_vs_random(agent, n_games=n)` correctly.
- **`scripts/run_baseline_eval.py`** — Standalone baseline evaluation that loads a model from GCS, auto-detects the latest run via `resolve_run_id()`, and logs results to MLflow.
- **`scripts/migrate_mlflow_to_sqlite.py`** — Automates migration from the deprecated file-store (`mlruns/`) to the SQLite backend (`mlflow.db`); supports `--dry-run` mode.
- **`scripts/local_training_run.py`** — Orchestrated local training run entry point; single command to run selfplay -> training -> evaluation locally with full MLflow instrumentation.
- **`scripts/launch_50iter_production_monitored.py`** (PR #78) — Wraps the production preset with `CIV6AZ_MLFLOW_*` env overrides for the P0 50-iter monitored run.

#### MLflow Monitoring Package (`alpha_zero/monitoring/`)

- **`alpha_zero/monitoring/__init__.py`** — Public API: exports `MLflowConfig` / `MonitoringConfig` (alias), `MLflowLogger`, `AlphaZeroMLflowEvaluator`, `TournamentMlflowLogger`, stateless metric helpers, `MLFLOW_AVAILABLE`, `parse_tag_string`, `get_default_tracking_uri`, plus the `mlflow` and `MlflowClient` module-level symbols for test patching.
- **`alpha_zero/monitoring/config.py`** — `MLflowConfig` dataclass (canonical) with `MonitoringConfig` alias. Field union of both PRs: `enabled`, `tracking_uri`, `registry_uri`, `experiment_name`, `run_name`, `tags`, `description`, `artifact_location`, `log_frequency`, `log_models`, `log_artifacts`, `log_system_metrics`, `nested_runs`, `fail_silently`, `request_timeout_seconds`, `eval_interval`, `log_grad_norms`. Constructors `from_dict` (dict / "k=v" string / list-of-pairs / `[{key,value}]`) and `from_env` (`CIV6AZ_MLFLOW_*` > `MLFLOW_*`).
- **`alpha_zero/monitoring/mlflow_logger.py`** — `MLflowLogger` class:
  - Dual-mode constructor: positional `MLflowConfig` OR keyword args (mutually exclusive).
  - Lifecycle aliases: `init`/`finish` (PR #78) and `start_run`/`end_run` + context manager (PR #79).
  - Run lifecycle management with correct `FAILED` vs `FINISHED` status on exit.
  - `log_params()`, `log_metrics()`, `log_metric()`, `set_tag()`, `set_tags()`, `log_artifact()`, `log_figure()`, `log_table()`, `log_text()`, `log_model_checkpoint()`, `log_iteration()`, `log_evaluation()`, `log_elo_update()`, `step_context()`.
  - **`log_evaluation_result()`** — logs 14 metrics from `EvaluationResult` / `WinRateResult`: 4 counts (`wins`, `losses`, `draws`, `total_games`) + 3 rates (`win_rate`, `draw_rate`, `loss_rate` as 0-1 fractions) + 7 game-level stats.
  - Param values truncated at 250 characters (MLflow limit).
- **`alpha_zero/monitoring/mlflow_evaluator.py`** — `AlphaZeroMLflowEvaluator`:
  - `compute_policy_entropy(logits)` — Shannon entropy of policy distribution.
  - `compute_value_mae(predictions, targets)` — Mean Absolute Error of value head.
  - `compute_policy_top1_accuracy(logits, targets)` — Top-1 accuracy of greedy policy.
  - `compute_action_diversity(action_sequences)` — Unique-action ratio across a game batch.
  - `compute_metrics(model, dataloader)` — Aggregates all four metrics over a dataset.
- **`alpha_zero/monitoring/metrics.py`** (PR #78) — Stateless helpers: `compute_value_correlation`, `compute_elo_spread`, `compute_policy_entropy` (all NaN-safe).
- **`alpha_zero/monitoring/tournament_dashboards.py`** (PR #78) — `TournamentMlflowLogger`: match / round / leaderboard / head-to-head facade.

#### New Utility (`alpha_zero/utils/`)

- **`alpha_zero/utils/env_loader.py`** — Zero-dependency `.env` loading (no `python-dotenv` required):
  - `load_civ6az_env(path)` — Loads `.env` file and merges into `os.environ` without overwriting existing vars.
  - `require_civ6az_env(key)` — Retrieves an env var or raises `RuntimeError` with a descriptive message.
  - `_parse_dotenv(text)` — Pure-Python parser handling quoted values, inline comments, and `export` prefixes.

#### New Documentation (`docs/`)

- **`docs/GCP_INFRA.md`** — GCP infrastructure reference (VM sizing, Artifact Registry, IAP tunnelling, cost breakdown).
- **`docs/architecture/ADR-gcp-resource-deployment.md`** — Architecture Decision Record: rationale for Vertex AI + GCS resource deployment strategy.
- **`docs/prd/prd-gcp-resource-deployment.md`** — Product Requirements Document for GCP resource deployment feature.

### Fixed

#### `scripts/post_run_evaluation.py` — EvaluationPipeline API

- **Wrong kwargs**: was calling `evaluate_vs_random(model=model, num_games=n, device=d)` - incorrect API.
- **Fix**: wraps model in `Civ6MCTS` and calls `evaluate_vs_random(agent, n_games=n)`.
- **Win rate type**: `EvaluationResult.win_rate` is a `WinRateResult` object, not a scalar `float`; all access sites updated.

#### `scripts/run_baseline_eval.py` — Hardcoded run_id & result access

- **Hardcoded run_id**: removed hardcoded production `run_id` default.
- **Auto-detection**: added `resolve_run_id()` to locate the most recent MLflow run automatically.
- **result.summary**: was treated as `dict`; it returns a `str` - fixed to use string formatting.
- **result.win_rate**: was accessed as `float`; it is a `WinRateResult` object - fixed across all callsites.

#### `alpha_zero/monitoring/mlflow_logger.py` — Lifecycle & param safety

- **`log_evaluation_result()`**: added method (14 metrics, 0-1 rate normalisation).
- **Lifecycle state machine**: `end_run()` now correctly sets status to `FAILED` on exception and `FINISHED` on clean exit.
- **Param truncation**: 250-character truncation for MLflow param values (API limit).
- **`start_run()` orphan-run guard** (post-review fix): refuses to open a nested run before `init()` has succeeded; logs a warning instead of leaking a top-level run outside the managed lifecycle.
- **`artifact_location` silent-drop warning** (post-review fix): if `MlflowClient` setup fails and `artifact_location` was configured (e.g. `gs://bucket/...`), emit a real `logger.warning` instead of a `debug` log so the misconfiguration is visible.

### Changed

- **Version**: 1.3.0 -> 1.6.0 (bumped past origin/main's 1.5.0 Sprint 5 release).
- **MLflow tracking**: migrated from file-store (`mlruns/`) to SQLite backend (`mlflow.db`); `migrate_mlflow_to_sqlite.py` automates the one-time migration.
- **Lint** (`ruff`): fixed `E501` line-too-long in `post_run_evaluation.py`; fixed `RUF002` en-dash in `run_baseline_eval.py` docstrings; dropped `RUF059` from per-file-ignores (rule introduced in ruff 0.9 not yet pinned).
- **CHANGELOG / NEXT_STEPS / PLANNING / README**: union-merged with origin/main's Sprint 5 entries.

#### Test Suite (81 new tests + 4 post-review additions)

| File | Tests | Covers |
| --- | ---: | --- |
| `tests/scripts/test_run_baseline_eval.py` | 39 | `run_baseline_eval.py` - arg parsing, `resolve_run_id`, GCS load, MLflow log, error paths |
| `tests/scripts/test_analyse_training_run.py` | 9 | `analyse_training_run.py` - metric fetch, trend analysis, edge cases |
| `tests/scripts/test_post_run_evaluation.py` | 11 | `post_run_evaluation.py` - pipeline wiring, ELO logging, random-agent baseline |
| `tests/unit/test_monitoring/test_mlflow_logger.py` | 24 + 4 | `MLflowLogger` - lifecycle, log_params, log_metrics, log_evaluation_result, truncation, failure state; orphan-run guard, artifact_location warning |
| `tests/unit/test_monitoring/test_mlflow_evaluator.py` | 12 | `AlphaZeroMLflowEvaluator` - entropy, MAE, top-1 accuracy, action diversity, `compute_metrics` |
| `tests/unit/test_monitoring/test_apply_override_dict.py` | 6 | `_apply_override` dict-merge fix for `CIV6AZ_MLFLOW_TAGS` (PR #78) |
| `tests/unit/test_monitoring/test_factory.py` | 6 | `create_mlflow_logger` factory wiring (PR #78) |
| `tests/unit/test_monitoring/test_metrics_helpers.py` | 18 | `compute_value_correlation`, `compute_elo_spread`, `compute_policy_entropy` (PR #78) |
| `tests/unit/test_monitoring/test_mlflow_config.py` | 27 | `MLflowConfig` defaults, `from_dict`, `from_env`, tag parsing (PR #78) |
| `tests/unit/test_monitoring/test_tournament_mlflow.py` | 8 | `TournamentMlflowLogger` (PR #78) |
| `tests/unit/test_orchestrator_mlflow_integration.py` | 7 | Orchestrator + MLflow end-to-end wiring (PR #78) |
| `tests/integration/test_mlflow_e2e.py` | 5 | Real MLflow file-backend roundtrip (gated by `pytest.importorskip("mlflow")`) |
| `tests/unit/test_utils/test_env_loader.py` | 18 | `env_loader` - `.env` parsing, quoting, comments, `export` prefix, `require_civ6az_env` errors |

**Total monitoring tests after merge: 179 passing in `tests/unit/test_monitoring/`** (113 from PR #79 + 66 from PR #78 + 4 added during code-review fixes).

## [1.5.0] — 2026-03-05 — Sprint 5: Type Safety — Breadth-First Mypy Stabilization

### Changed — Sprint 5

#### E1: Breadth-First Mypy Type Safety (58 files, ~153 errors fixed)

- **`hierarchical/`** package (32→0): `config.py`, `hierarchical_network.py`, `goal_types.py`, `hierarchical_mcts.py`, `level_controller.py`, `goal_encoder.py`, `training_integration.py` — `no-any-return`, `no-redef`, `assignment`, `arg-type`, `return-value` ignores for torch/numpy return types, union narrowing, and dict arithmetic
- **`cloud/gcp/training_worker.py`** (20→0): Added `TYPE_CHECKING` imports for `optim`, `Profiler`, `diagnostics`, `report` types; replaced `object | None` signatures with proper types
- **`training_civ6.py`** (8→0): `arg-type` ignores for protocol-conformant MCTS/env calls, `int()` cast for numpy `int64` action_space_size
- **`training/muzero_trainer.py`** (7→0): `operator` ignores for dynamic `self.network.*` method calls
- **`pbt/`** (16→0): `mutations.py`, `population.py`, `scheduler.py` — numpy/dict arithmetic returns
- **`utils/`** (41→~3): `rag_client.py`, `wandb_logger.py`, `llm_client.py`, `checkpoint.py`, `environment_tuning.py`, `logging_config.py`, `simple_mcts.py`
- **`cloud/`** stale-ignore sweep: Removed 15 unused `type: ignore` comments across 12 files (`vertex_orchestrator.py`, `vertex.py`, `gcs_backend.py`, `monitoring.py`, `gcs_storage.py`, `selfplay_worker.py`, `storage.py`, `vertex_trainer.py`, `vertex_jobs.py`)
- **`core/`** (23→~4): `civ6_mcts.py`, `civ6_network.py`, `config.py`, `mixins.py`, `network_heads.py`, `reflection_generator.py`, `reflection_memory.py`, `transformer_network.py`
- **`distributed/`** (28→~8): `actor.py`, `coordinator.py`, `ddp_learner.py`, `learner.py`, `parameter_server.py`, `shared_storage.py`
- **`optimizations/`** (9→~3): `auxiliary_targets.py`, `benchmarks.py`, `playout_cap.py`, `policy_pruning.py`
- **Additional files**: `rag/config/settings.py`, `envs/microciv_enhanced.py`, `envs/vectorized_env.py`, `gameplay/fog_of_war.py`, `inference/client.py`, `interfaces/unciv_interface.py`, `training/diagnostics.py`, `training/imitation_pretraining.py`, `training/training_safeguards.py`

#### Ruff Lint Auto-Fix

- Auto-fixed 15 unused import errors (`F401`) across test and source files

### Stats

- 58 files changed, +230 / -187 lines
- ~153 mypy errors fixed (251→~98, **61% reduction**)
- 7 commits, 0 test regressions

## [1.4.0] — 2026-03-05 — Sprint 4: Type Safety Expansion

### Added

- **Mypy strict overrides** for `alpha_zero.evaluation.*` and `alpha_zero.envs.*` packages (`pyproject.toml`)
- Explicit type annotations for `run_debug_selfplay.py` validators and config

### Changed — Sprint 4

#### E5: Type Safety Expansion (14 files)

- **`evaluation/config.py`**: `Callable` type hint for `env_mappings`
- **`evaluation/baselines.py`**: `dtype=np.float32` for noise addition, assert-narrowed MCTS, `hasattr` guard for `reset()`
- **`evaluation/baseline_agents.py`**: `int()` cast for MCTS `select_action` return
- **`evaluation/evaluator.py`**: Forward type declaration for `DiversityTracker | None`
- **`evaluation/reports.py`**: Explicit `dict[str, Any]` type annotation for comparison dict
- **`evaluation/evaluation_pipeline.py`**: Widened `_run_evaluation` opponent type, wraps MCTS opponents with `MCTSAgentWrapper`
- **`evaluation/muzero_vs_alphazero_benchmark.py`**: Removed 6 unused `type: ignore` comments
- **`envs/microciv.py`**: `int()` casts for numpy `integers()`, `type: ignore[misc]` for ClassVar
- **`envs/microciv_enhanced.py`**: `type: ignore[return-value]` for render
- **`envs/civrealm_wrapper.py`**: `type: ignore` for numpy overload, ClassVar, render override
- **`envs/docker_config.py`**: `float()` cast for `min()` return
- **`envs/env_factory.py`**: Variable rename to avoid assignment type mismatch
- **`envs/real_civ6_env.py`**: ClassVar, union-attr, override, `float()` cast
- **`envs/vectorized_env.py`**: `list()`/`int()` casts for no-any-return

#### Debug Self-Play Type Fixes

- **`run_debug_selfplay.py`**: Explicit `list[str]` annotations, renamed shadowed `expected_shape` variables, `assert` guards for Optional validators, `Callable` import

### Stats

- 15 files changed, +46 / -35 lines
- 0 mypy errors in `alpha_zero.envs.*` and `alpha_zero.evaluation.*`

## [1.3.0] — 2026-03-04 — Sprint 3: Convergence, Batch, N-Player

### Added — Sprint 3

#### Convergence Validation (Epic 2)

- **`scripts/validate_v130_training.py`**: Local validation script for v1.3.0 training fix
  - Checkpoint round-trip weight preservation
  - Loss decrease trend across training iterations
  - Win-rate improvement vs random player baseline
- **`tests/integration/test_convergence_validation.py`**: 6 integration tests

#### Batch Self-Play Cloud Validation (Epic 3)

- **`tests/integration/test_batch_selfplay_integration.py`**: 12 tests — vectorized env lifecycle, batch MCTS config, trajectory validation, schema consistency
- **`tests/integration/test_selfplay_worker_batch.py`**: 17 tests — batch mode detection, orchestrator passthrough, temperature scheduling, CLI parsing
- **`docs/prd/prd-batch-selfplay.md`**: Product requirements document

#### N-Player MicroCiv Foundation (Epic 5)

- **`num_players` parameter**: `MicroCivEnv(num_players=2..6)` — backwards-compatible, default=2
- **Angular spawn distribution**: `_compute_start_positions()` places N players evenly
- **Modular turn cycling**: `(current_player + 1) % num_players`
- **N-player victory**: Last-player-standing elimination
- **N-player truncation**: Most-cities tiebreak (None for tie)
- **`tests/integration/test_nplayer_microciv.py`**: 51 tests
- **`docs/prd/prd-nplayer-microciv.md`**: Product requirements document

#### DDP Test Stabilization (Epic 4)

- **`tests/integration/test_ddp_initialization.py`**: Fixed 17 attribute mismatches, removed 5 xfails → 22/22 pass

### Changed

- **CI/CD Hardening (Epic 1)**: Pinned `ruff==0.8.0`, `mypy==1.13.0`
- **`PLANNING.md`**: Sprint 3 epics and milestones
- Fixed lint errors in `inference_engine.py` and `inference_server.py`

### Stats

- 86 new tests, 22 fixed — 13 files changed, +1,935 / -149 lines

---

## [1.3.0] — 2026-02-23 — Training Worker Fine-Tuning (earlier 1.3.0 point release)

> Note: two releases carried the `1.3.0` number (this fine-tuning fix and the
> 2026-03-04 "Sprint 3" entry above). Both are retained for historical accuracy.

### Fixed — Training Worker Loads Base Model for Fine-Tuning

#### Critical Bug Fix: Training From Scratch

The training worker (`training_worker.py`) was creating a **fresh randomly-initialized model** each iteration instead of loading the current best model from GCS and fine-tuning it. This made it impossible for newly trained models to beat the incumbent champion in evaluation.

- **Impact**: Production run v1.2.0 completed 50 iterations with **zero model promotions** — v218 remained champion for all 50 iterations (~$28.55 wasted)
- **Root cause**: `training_worker.py` called `create_model()` without loading existing weights; no `--model_version` arg existed
- **Fix**: Added `--model_version` CLI argument to `training_worker.py` that loads pre-trained weights from GCS before training begins

#### Changes

- **`training_worker.py`**: Added `--model_version` CLI arg; when set, loads `state_dict` from GCS via `GCSModelStorage.load_model()` before DDP wrapping
- **`vertex_orchestrator.py`**: `build_training_extra_args()` now accepts `model_version` kwarg and emits `--model_version=N`; `run_training_phase()` passes `model_version` through to training job; main loop passes current `model_version` to training phase
- **New tests**: 5 tests across `test_training_worker.py` and `test_orchestrator_pipeline.py` verifying arg parsing, weight loading flow, and orchestrator plumbing

#### Verification

After this fix, training iterations will:
1. Start with low loss (pre-trained weights, not ~6.0 random init)
2. Progressively improve policy quality across iterations
3. Produce models that can beat the incumbent in evaluation (>55% win rate)

---

## [1.2.0] — 2026-02-21

### Added — Phase 17: Training Readiness & Production Launch

#### Action Mask in Training Pipeline

- **5-tensor TensorDataset**: Selfplay workers now store `trajectory["action_masks"]` alongside spatial/vector/policies/values
- **Masked cross-entropy loss**: Training worker applies `target *= mask; target /= target.sum(-1, keepdim=True).clamp(1e-8)` so the network learns only over legal actions
- **Smoke-tested**: Phase 17 container validates action_mask flow from selfplay → trajectory → training_worker

#### W&B Group Coordination

- **`WANDB_GROUP` / `WANDB_RUN_NAME`** env vars added to `_wandb_env_vars()` in `vertex_jobs.py`
- **Orchestrator group propagation**: `vertex_orchestrator.py` sets `os.environ["WANDB_GROUP"] = run_name` after W&B init; each phase sets `WANDB_RUN_NAME=f"{phase}-iter{N:03d}"` with `finally` cleanup
- **Eval worker W&B**: Full `WandbLogger` init/log/finish added to `evaluation_worker.py`; logs `eval/win_rate`, `eval/draw_rate`, `eval/games_per_minute` at `step=iteration`

#### Evaluation Retry & Circuit Breaker

- **`run_evaluation_phase()` max_retries=2**: Evaluation now retries with `compute_retry_delay()` exponential backoff before counting toward `consecutive_failures`
- **Circuit breaker**: Eval failures after max_retries now increment `consecutive_failures`; `max_consecutive_failures=3` halts the entire run
- **`_EVAL_MACHINE_TYPE`**: Constant replaces hard-coded `"n1-standard-4"` string in evaluation job creation

#### Learning Rate Forwarding

- **`--learning_rate` arg**: Added to `vertex_orchestrator.py` CLI; `build_training_extra_args()` always emits `--learning_rate=N` to training workers
- **Backwards compatibility**: Uses `getattr(args, 'field', default)` pattern for all new args

#### MockStorageBackend Centralization

- **`tests/mocks/cloud_mocks.py`**: `MockStorageBackend` and `MockGCSStorage` moved from 3 test files to centralized mocks module
- Reduces test code duplication and ensures consistent mock behavior across all cloud unit tests

#### GCS Trajectory Cleanup

- **`scripts/cleanup_trajectories.py`**: CLI tool to list/dry-run/delete old trajectory batches from GCS
- **`GCSTrajectoryStorage.list_iteration_stats()`** and **`delete_iterations()`**: New storage methods for programmatic trajectory management

#### Container v1.2.0 (Cloud Build c72f98e9)

- **Artifact Registry**: `us-central1-docker.pkg.dev/hrmtrain/civ6az/civ6az-training:v1.2.0`
- **`cloudbuild.yaml` substitutions**: `_TAG_NAME` / `_IMAGE` substitution block; use `--substitutions=_TAG_NAME=vX.Y.Z` to override at submit time; all hard-coded version strings replaced with `${_IMAGE}:${_TAG_NAME}`
- **`dockerfiles/Dockerfile.vertex`**: Changed `requirements-runtime.txt` → `requirements-container.txt` (runtime file was deleted in cleanup)
- **All 8 Cloud Build steps green**: lint → build → smoke-test → test-selfplay → test-training → test-muzero-selfplay → test-orchestrator-guard → test-evaluation → push

### Changed

- **`DEFAULT_MCTS_TYPE`**: `"civ6"` → `"gumbel"` in `config.py`; GumbelMCTS is now the default for all new runs
- **`torch>=2.0.0`**: Updated from `>=1.13.0` in `requirements-container.txt`
- **`pytest-timeout=120`**: Added to `pyproject.toml` addopts + dev deps; prevents indefinite hangs on Windows
- **`conftest` fixture fix**: `np.ones(100)` → `np.ones(376)` in `sample_trajectory_data` (action_space_size alignment)
- **Version**: `0.14.1` → `1.2.0` (major bump for production readiness milestone)
- **Stale tests fixed**: All `test_default_mcts_type_is_civ6` → `_is_gumbel` across 3 test files
- **`alpha_zero.utils.compat.UTC`**: Python 3.10 compatibility shim already in place; container runs Python 3.10.12

### Removed

- **`TrajectoryDataset`**: Dead class removed from `training_worker.py`
- **`tests/stress/`**: Empty stress test directory deleted
- **`tests/cloud/integration/`**: Empty cloud integration test directory deleted
- **`scripts/validate_phase1.py`**: Obsolete phase-specific validation script deleted
- **`requirements-runtime.txt`**: Merged into `requirements-container.txt`; deleted
- **`--encoder_type` arg**: Dead arg removed from `vertex_orchestrator.py` (encoder is now saved in model_config)

### Production Run v1.2.0 (2026-02-21 — ACTIVE)

| Parameter | Value |
|-----------|-------|
| Container | `civ6az-prod-v120` on `civ6az-orchestrator` VM |
| Iterations | 50 |
| Workers | 4 × 50 games = 200 games/iter |
| MCTS | GumbelMCTS 16 sims, max_turns=30 |
| LR | warmup_cosine, 0.001→0.0001, value_lr_mult=0.1 |
| Start model | v218 (auto-detected from GCS) |
| W&B run | `dashing-firebrand-1393` |
| W&B URL | <https://wandb.ai/ianshank-none/civ6-alphazero/runs/ukxjr0uz> |

---

## [0.14.1] — 2026-02-18

### Added — Hex Crystalline Encoder & A/B Training Comparison

#### Crystalline Hex Spatial Encoder (`alpha_zero/core/hex_encoder.py`) — NEW

- **HexSpatialEncoder**: Hex-topology-aware spatial encoder as drop-in replacement for `PatchEmbed`
  - Axial coordinate embedding for native hexagonal grid representation
  - Crystalline attention layers with hex-neighbor masking (6-neighbor connectivity)
  - Multi-scale hex convolutions capturing local and regional spatial patterns
  - Ring-distance positional encoding (vs. Cartesian grid in PatchEmbed)
- **HexConv2d** (`hex_conv.py`): Hex-neighbor convolution with configurable ring radius
- **CrystallineAttention** (`crystalline_layers.py`): Attention restricted to hex-topology neighborhoods
- **EncoderRegistry** (`encoder_registry.py`): Factory for creating encoders by name (`patch_embed`, `hex_crystalline`)
- Fully integrated into `Civ6TransformerNetwork` via `TransformerConfig.encoder_type` field

#### Cloud Pipeline Encoder Propagation (5 files modified)

- **`vertex_orchestrator.py`**: Added `--encoder_type` and `--agent_id` CLI args with propagation to all worker types
- **`training_worker.py`**: `--encoder_type` arg passed to `create_model()` → `TransformerConfig`
- **`selfplay_worker.py`**: `--encoder_type` arg for fallback model loading when `model_config_dict` is absent
- **`evaluation_worker.py`**: `--encoder_type` arg for consistency (models auto-load via saved config)
- **`vertex_jobs.py`**: `CIV6AZ_ENCODER_TYPE` env var passed to all Vertex AI containers

#### A/B Comparison Infrastructure

- **`scripts/compare_training_runs.py`**: W&B-based comparison script pulling metrics for two runs
  - Loss curves (policy/value/total), win rate, ELO comparison, summary table
  - Generates markdown report and PNG plots via matplotlib
- **`scripts/launch_ab_run.py`**: Local A/B run launcher with `.env` loading and dry-run mode
- **`scripts/vm_ssh.py`**: SSH helper for orchestrator VM via IAP tunnel
- **`scripts/vm_deploy_ab.sh`**: VM deployment script for Run A (patch_embed baseline)
- **`scripts/vm_launch_run_b.sh`**: Auto-launcher for Run B after Run A completes (hex_crystalline)

#### Python 3.10 Compatibility Shim

- **`alpha_zero/utils/compat.py`**: Version-aware `UTC` re-export for Python 3.10 containers
  - `datetime.UTC` was added in Python 3.11; container base image uses 3.10
  - 40 files updated to use `from alpha_zero.utils.compat import UTC`

#### Gameplay Systems (MicroCiv Enhancements)

- **Terrain system** (`envs/micro_civ_terrain.py`): 8 terrain types with hex-grid movement costs, visibility, and defense bonuses
- **Fog of war** (`envs/micro_civ_fog.py`): Per-player visibility with sight-range mechanics and exploration state
- **Tech tree** (`envs/micro_civ_tech.py`): 15-tech tree with prerequisites, era progression, and unlock effects
- **Combat system** (`envs/micro_civ_combat.py`): Terrain-aware combat with flanking, fortification, and ranged attacks

> **Erratum (2026-11-19).** The four files named in this section (`envs/micro_civ_terrain.py`, `envs/micro_civ_fog.py`, `envs/micro_civ_tech.py`, `envs/micro_civ_combat.py`) are not present in the tree today. The gameplay systems live in `alpha_zero/gameplay/` (terrain, fog of war, economy, city growth, combat, victory). No tech tree is present anywhere in the tree; one is planned (`kb/specs/20261119-game-mechanics-plan.md`, GM-S2). This checkout's history was not searched to say where the files went. The entry above is left as written.

#### Test Suite

- `tests/cloud/unit/test_encoder_pipeline_plumbing.py` — 22 tests for encoder_type CLI propagation
- `tests/unit/test_hex_encoder.py` — Hex encoder unit tests (spatial encoding, attention, registry)
- `tests/unit/test_hex_conv.py` — Hex convolution tests
- `tests/unit/test_crystalline_layers.py` — Crystalline attention tests
- `tests/unit/test_terrain_coverage.py` — Terrain system coverage tests
- 211 hex encoder tests + 792 cloud tests passing

### Changed

- Version: `0.13.0` → `0.14.1`
- Docker image: v0.13.0 → v0.14.1 (`gcr.io/hrmtrain/civ6az-training:v0.14.1`)
- Container base: Python 3.10 compatibility via `alpha_zero.utils.compat.UTC` shim (40 files)
- `.gitignore`: Added A/B comparison artifacts, inference benchmarks
- Total tests: 4,893+ → 5,100+ (hex encoder, cloud pipeline, gameplay systems)

#### A/B Training Comparison (Active)

- **Run A**: `vibrant-snowball-1038` (cbgz7tco) — patch_embed baseline, 20 iterations, agent_id=ab_patch_embed
- **Run B**: Auto-launches after Run A — hex_crystalline, 20 iterations, agent_id=ab_hex_crystalline
- **VM**: civ6az-orchestrator (e2-small, us-central1-a), Docker v0.14.1
- **Estimated cost**: ~$5.00 total for both runs

---

## [0.13.0] — 2026-02-14

### Added — Standalone Tournament Worker & Civ6 Lua Integration

#### Standalone Tournament Worker (`alpha_zero/cloud/gcp/tournament_worker.py`) — NEW

- **CLI-based tournament runner**: Runs ELO-rated round-robin tournaments across GCS model versions independently of the training pipeline
  - `--model_stride`: Evaluate every Nth model (default: 1) for faster tournaments across many versions
  - `--games_per_matchup`: Games per model pair (default: 6) with alternating sides
  - `--mcts_type`, `--mcts_simulations`: MCTS configuration for tournament play
  - `--output_path`: Save tournament results JSON locally
  - Reuses `arena.run_arena()` for fair game play with alternating starting player
- **VertexTournamentJob**: Vertex AI job wrapper for cloud-based tournament execution
- **Model loading head dimension inference**: Older models (v0-v29) missing `policy_hidden_dim`/`value_head_dim` in saved configs are now inferred from `state_dict` tensor shapes, enabling mixed-architecture tournaments

#### Civ6 Lua Integration & Python Bridge Fixes (PR #46)

##### Python Bridge Fixes

- `action_converter.py`: `int()` → `round()` for coordinate scaling (fixes off-by-one at grid boundaries); extracted `_ITEM_HASH_RANGE` constant
- `config.py`: Added `typing.Any` import; typed `kwargs` dict
- `file_bridge.py`: Extracted `_MAX_RETRY_BACKOFF_SECONDS` constant; explicit float/bool casts for robustness
- `protocol.py`: Added `to_dict()` methods on TileData, UnitData, CityData, PlayerData, LegalAction; added `CommandMessage.create_single()` factory; added `civics_researched`/`current_civic` fields to PlayerData
- `state_converter.py`: Extracted `_ESTIMATED_TOTAL_TECHS`/`_ESTIMATED_MAX_SCORE` constants; implemented `_extract_civics()` with `_normalize_civic_name()`; `int()` → `round()` in `inverse_scale_coords`

##### Lua Mod Fixes

- `ActionExecutor.lua`: `UnitManager.MoveUnit` → `RequestOperation` (correct Civ6 API); `safeGetUnit`/`safeGetCity` helpers; new handlers (sleep, promote, delete, buy, citizen, diplomacy stubs)
- `Main.lua`: Remove duplicate event registrations; re-entrance guard; fix polling handle leak; graceful shutdown
- `StateExporter.lua`: Nil guards throughout; hex-grid 6-neighbor offsets (was square 8-dir); CanProduce items; civics export; enemy unit detection
- `FileIO.lua`: `shellEscape()` for injection prevention; content-hash change detection for efficient polling
- `Config.lua`: Cross-platform PATH_SEP; path traversal prevention; JSON config loading
- `Logger.lua`: Log rotation at 5MB file size

#### Test Suite

- `tests/cloud/unit/test_tournament_worker.py` — 42 tests (model discovery, matchup generation, ELO computation, CLI args, GCS integration, error handling)
- `tests/unit/test_action_converter.py` — +448 lines (unit/city/tech action conversion, legality checking, find_unit/city_idx, valid action fallback)
- `tests/unit/test_bridge.py` — +200 lines (retry delays, heartbeat, poll_ack, errors, send_command_with_retry, config validation)
- `tests/unit/test_bridge_protocol.py` — +126 lines (unskipped 7 tests: to_dict, create_single, round-trip serialization)
- `tests/unit/test_state_converter.py` — +113 lines (coordinate scaling round-trip, civics extraction, constant values)

### Changed

- Version: `0.12.0` → `0.13.0`
- Total tests: 3,678 → 4,893+ (33% increase)
- GCS models: 30 (v0-v29) → 80 (v0-v79) from 50-iteration training run
- `.gitignore`: Added tournament worker artifacts, Lua mod IPC communication files
- `evaluation_worker.py`: Head dimension inference from state_dict for older model compatibility
- `vertex_orchestrator.py`: 6 new CLI args for tournament control, refactored `run_post_run_evaluation()`
- `config.py`: Added H100 GPU pricing to `DEFAULT_GPU_COSTS`

#### Live Training Run (Phase 15: golden-dream-542)

- **50/50 iterations** on Vertex AI with value_lr=0.1x, warmup_cosine LR schedule
- **80 model versions** (v0-v79) saved to GCS
- **Standalone tournament** running (17 models, stride=5, 136 matchups, ~17h estimated)
- **Cost**: ~$4.63 total (50 iterations, 2 workers, 50 games/worker)

---

## [0.12.0] — 2026-02-12

### Added — Phase 15: Scaled Training & Value Head Stabilization

#### Separate Policy/Value Head Learning Rates (`training_worker.py`)

- **Per-head LR multipliers**: `--value_lr_multiplier` and `--policy_lr_multiplier` CLI args (default 1.0)
  - Optimizer split into 3 parameter groups: encoder, policy_head, value_head
  - Each group has independent learning rate scaled by its multiplier
  - `base_lr_ratio` stored per group so LR scheduler preserves ratios during warmup/cosine decay
- **Per-head W&B logging**: `train/learning_rate_encoder`, `train/learning_rate_policy_head`, `train/learning_rate_value_head`
- **Orchestrator pass-through**: `vertex_orchestrator.py` accepts and forwards multiplier args to training worker (only when non-default, backwards-compatible via `getattr`)

#### Test Suite (8 new tests)

- `tests/unit/test_phase15_value_head_lr.py` — 8 tests:
  - `test_param_groups_created` — 3 param groups with correct names, LRs, and full param coverage
  - `test_default_multipliers_equivalent` — Both=1.0 produces uniform LRs
  - `test_scheduler_preserves_ratios` — After scheduler step, value head LR stays 0.1x encoder LR
  - `test_train_epoch_separate_lrs` — Mini training loop completes with separate per-head LRs
  - `test_parse_args_multiplier_flags` — CLI args parse correctly with explicit values
  - `test_parse_args_multiplier_defaults` — Multiplier defaults are 1.0
  - `test_orchestrator_passes_multiplier_args` — `build_training_extra_args` includes multipliers only when non-default
  - `test_orchestrator_skips_default_multipliers` — Omits multipliers when both are 1.0

### Changed

- Version: `0.11.0` → `0.12.0`
- Docker image: v0.11.0 → v0.12.0 (`gcr.io/hrmtrain/civ6az-training:v0.12.0`)
- Smoke test: soft-music-538 (1-iter, $0.12, passed)
- Live run: golden-dream-542 (50-iter, value_lr=0.1x, eval=25 games, trajectory_window=5, warmup_cosine)

---

## [0.11.0] — 2026-02-11

### Added — Phase 14: Learning Signal Validation & Training Diagnostics

#### Training Diagnostics (`alpha_zero/training/diagnostics.py`) — NEW

- **TrainingDiagnostics**: Real-time training health monitoring
  - `compute_policy_entropy(logits)` — Policy entropy for exploration quality tracking
  - `compute_value_accuracy(predicted, target)` — Value head accuracy (sign accuracy, correlation, MAE)
  - `compute_gradient_stats(model)` — Per-layer gradient norms and overall statistics
  - `detect_training_stall(losses, window)` — Loss plateau detection via coefficient of variation
  - Configurable `window_size` for rolling statistics

#### LR Scheduling in Training Worker (`training_worker.py`)

- 6 LR schedule types: constant, linear, cosine, warmup_cosine, exponential, step
- CLI args: `--lr_schedule_type`, `--lr_initial`, `--lr_final`, `--lr_warmup_steps`, `--lr_decay_steps`
- Integrates with `HyperparameterScheduler` from `alpha_zero.orchestrator.scheduler`
- `--weight_decay` and `--diagnostic_window` CLI args

#### Training Worker Enhancements (`training_worker.py`)

- **TrainingDiagnostics integration**: Per-step policy entropy, value accuracy, gradient stats
- **TrainingReport integration**: Periodic training reports with loss/grad/throughput summaries
- **PerformanceProfiler integration**: Timing sections for forward_pass and backward_pass
- **Spatial dimension validation**: Raises `ValueError` on spatial tensor shape mismatch
- **W&B per-step metrics**: diagnostics logged via `wandb_logger.log_training_step(**diagnostic_kwargs)`

#### Self-Play Temperature (`selfplay_worker.py`)

- Wired temperature to `select_action()` call (was hardcoded to 1.0)
- MCTS config override filtering by variant — prevents passing c_puct/dirichlet_* to GumbelMCTS

#### Orchestrator Stall Detection (`vertex_orchestrator.py`)

- **`detect_stall()`**: Checks if recent eval win rates show improvement
- **`compute_win_rate_trend()`**: Linear regression on win rate history
- CLI args: `--stall_lookback`, `--stall_threshold`
- W&B alerts on stall detection

#### TransformerConfig Defaults Aligned

- `TransformerConfig` defaults now match `NetworkArchitectureConfig`: spatial_size=8, action_space_size=376, embed_dim=64, num_layers=6
- Prevents silent architecture mismatch when creating models without explicit config

#### Test Suite (83 new tests)

- `tests/unit/test_phase14_diagnostics.py` — 35 tests (entropy, value accuracy, gradient stats, stall detection)
- `tests/unit/test_phase14_selfplay.py` — 20 tests (temperature wiring, MCTS config filtering)
- `tests/unit/test_phase14_training_worker.py` — 13 tests (train_epoch, parse_args, prepare_dataset, edge cases)
- `tests/unit/test_phase14_orchestrator.py` — 14 tests (stall detection, win rate trend, build_training_extra_args)
- `tests/unit/test_phase14_config_defaults.py` — 1 test (TransformerConfig matches NetworkArchitectureConfig)

### Changed

- Version: `0.10.2` → `0.11.0`
- Docker image: v0.10.2 → v0.11.0

#### Live Training Validation (sunny-fog-469)

- **20/20 iterations**, 377.5 min, **$2.44 total cost**
- **Promotions**: v6→v19 (iter 10, 70% WR), v19→v26 (iter 17, 60% WR)
- **Tournament**: 23 models, 253 matchups, 1518 games — v28 #1 (1529.7 ELO)
- **Policy loss**: steadily decreasing (1.21→0.63) — strongest learning signal
- **Value head**: unstable (correlation 0.07-0.91) — addressed in Phase 15 via separate LR

---

## [0.10.2] — 2026-02-10

### Fixed — Live Training Bug Fixes

- **Legacy model config fallback**: Models v0-v2 (saved before Phase 13) had no `model_config`. The fallback was using `TransformerConfig()` defaults (embed_dim=256, spatial_size=16) causing size mismatch errors. Fixed to use `NetworkArchitectureConfig` pipeline defaults (embed_dim=64, board_size=8) in both `selfplay_worker.py` and `evaluation_worker.py`
- **Training worker model_config persistence**: Training worker now saves `model_config` dict (via `dataclasses.asdict()` + Enum→value conversion) alongside model weights to GCS, enabling future models to load with correct architecture
- **Post-run tournament version range**: Fixed bug where `get_initial_model_version()` was called after the training loop (returning latest=5) instead of saving initial version before the loop. Tournament `range(5, 3)` was empty. Fixed to use `range(initial_model_version, latest_version + 1)`
- **Test fixes**: Updated `test_load_model_legacy_no_config`, `test_load_model_bad_config_falls_back`, and `test_load_model_legacy_format` to create state dicts matching pipeline architecture (embed_dim=64) instead of TransformerConfig defaults (embed_dim=256)

### Changed

- Docker image: v0.10.1 → v0.10.2 (`gcr.io/hrmtrain/civ6az-training:v0.10.2`)
- Validated with live Vertex AI run: trim-night-121 (1-iter + tournament, $0.06)

---

## [0.10.0] — 2026-02-09

### Added — Phase 13: Multi-Iteration Training & Post-Run Evaluation

#### NetworkArchitectureConfig (`alpha_zero/cloud/gcp/config.py`)

- **NetworkArchitectureConfig** dataclass: Single source of truth for architecture defaults
  - `board_size=8`, `action_space_size=376`, `spatial_channels=13`, `vector_dim=64`, `num_layers=6`, `embed_dim=64`
  - `from_env()` class method for environment variable overrides (`CIV6AZ_BOARD_SIZE`, etc.)
- Added `network: NetworkArchitectureConfig` field to `GCPConfig`

#### Shared Arena Module (`alpha_zero/cloud/gcp/arena.py`) — NEW

- **`run_arena()`**: Extracted from `evaluation_worker.py` into reusable module
  - Plays N games between two models with alternating sides
  - Returns `ArenaResult` dataclass (wins, losses, draws, win_rate)
  - Used by both evaluation_worker and post-run tournament
- **`ArenaResult`**: Dataclass with `to_dict()` serialization

#### Orchestrator W&B Logging (`vertex_orchestrator.py`)

- Orchestrator-level W&B initialization (opt-in via `WANDB_ENABLED` env var)
- Per-iteration metrics: `orchestrator/iteration`, `orchestrator/model_version`, `orchestrator/phase_*_duration`
- Cost tracking: `orchestrator/iteration_cost`, `orchestrator/cumulative_cost`
- Evaluation metrics: `orchestrator/eval_win_rate`, `orchestrator/eval_accepted`
- Final summary: total iterations, success/fail counts, total cost, total duration

#### Post-Run Tournament (`vertex_orchestrator.py`)

- **`run_post_run_evaluation()`**: Round-robin tournament across all model versions
  - Loads models from GCS, runs arena games locally on orchestrator machine
  - Computes ELO ratings (K=32, starting 1500.0)
  - Logs to W&B (`tournament/elo_*`, `tournament/best_model`, `tournament/best_elo`)
  - Saves results JSON to GCS (`tournament/post_run_results.json`)
- CLI flags: `--post_run_tournament`, `--tournament_games`, `--tournament_mcts_sims`

#### Evaluation Worker Migration

- Migrated from `MicroCivNetwork` (legacy, 381 actions) to `Civ6TransformerNetwork`
- Loads `model_config` from GCS for correct architecture reconstruction
- Handles enum string conversion (`norm_type`, `attention_type`)
- Handles legacy models without config (falls back to `NetworkArchitectureConfig` defaults)

### Fixed — 6 Critical Bugs

| # | File | Bug | Fix |
|---|------|-----|-----|
| 1 | `selfplay_worker.py` | `action_space_size` default `381` | Changed to `376` |
| 2 | `selfplay_worker.py` | `num_res_blocks=8`, `num_filters=256` | Changed to `6`, `64` |
| 3 | `training_worker.py` | `board_size=16`, `action_space_size=381`, etc. | Changed to `8`, `376`, `6`, `64` |
| 4 | `training_worker.py` | `prepare_dataset(trajectories, args.action_space_size)` | Pass `None` (uses TransformerConfig default) |
| 5 | `evaluation_worker.py` | Uses `MicroCivNetwork` (legacy) | Migrated to `Civ6TransformerNetwork` |
| 6 | `vertex_orchestrator.py` | `if new_version is not None` always True | Removed dead branch |

### Changed

- Docker image: v0.9.0 → v0.10.0 (`gcr.io/hrmtrain/civ6az-training:v0.10.0`)
- Version: `0.9.0` → `0.10.0`
- `container_healthcheck.py`: Added `arena` module to import check

#### Test Suite (Phase 13)

- `tests/cloud/unit/test_arena.py` — Arena module unit tests
- `tests/cloud/unit/test_config_network.py` — NetworkArchitectureConfig tests
- `tests/cloud/unit/test_orchestrator_wandb.py` — Orchestrator W&B logging tests
- `tests/cloud/unit/test_post_run_evaluation.py` — Post-run tournament tests
- Updated `test_evaluation_worker.py` — Migrated to Civ6TransformerNetwork
- Updated `test_selfplay_worker.py` — Updated legacy format test

#### Live Validation

- **wandering-yogurt-88**: 3-iteration run, 54.5 min, $0.32 — all phases succeeded
- **trim-night-121**: 1-iteration + post-run tournament, $0.06 — tournament produced ELO rankings, saved to GCS
- GCS models: v0 through v6

---

## [0.9.0] — 2026-02-10

### Changed — Phase 11: Code Quality, Tech Debt Reduction & Production Hardening

#### Dead Code Removal (~14,600 LOC)

- Deleted `agentic_framework/` directory (41 modules, 14,600 LOC) — confirmed zero imports from `alpha_zero/`
- Removed `agentic_framework/` from ruff check in CI, pyproject.toml per-file-ignores

#### Deprecated Modules (with warnings, not deleted)

- `alpha_zero/mechanics/` — 12 files, 223 tests; future Civ6 integration
- `alpha_zero/human_interface/` — 5 files, 58 tests; future Human vs AI
- `alpha_zero/integration/game_connector.py` — 38 tests; future CivRealm integration
- Each `__init__.py` emits `DeprecationWarning` on import

#### XFailed Test Fixes (16 of 27 → passes)

- Fixed 2 `test_vertex_trainer.py` tests (outdated mock constructor params)
- Fixed 1 `test_e2e_llm.py` test (AsyncOpenAI mock chain)
- Fixed 1 `test_production_resilience.py` test (mock patching path)
- Fixed 1 `test_run_muzero_training.py` test (policy sum tolerance)
- Fixed 5 `test_state_extraction.py` tests (mock dataclass alignment with StateConverter)
- Fixed 1 `test_hierarchical_network.py` test (INVALID_ACTION_LOGIT constant)
- Fixed 1 `test_action_masks.py` test (per-batch all-masked check)
- Fixed 1 `test_training.py` test (checkpoint resume API)
- Fixed 1 `test_real_civ6_env.py` test (CivRealmWrapper mock sync)
- Remaining 13 xfails: 12 DDP tests (different API) + 1 hierarchical action space (deferred to Phase 14)

#### Deprecated `datetime.utcnow()` Migration (19 files)

- Replaced `datetime.utcnow()` with `datetime.now(UTC)` across 19 files
- Added `from datetime import UTC` imports (Python 3.12+ deprecation fix)
- Files: logging_config.py, tournament (config/elo/history/league), evaluation (reports), pbt (scheduler/coordinator), cloud (gcs_storage/preemption_handler/cost_monitor), core (reflection_memory), rag (5 files), human_interface (2 files)

#### Logging Consolidation

- **`logging_config.py` is now canonical** — absorbs MetricsTracker, TrainingLogger, GameLogger, PerformanceProfiler, CircularBuffer, LogConfig from old `logging.py`
- **`logging.py` is now a thin re-export** with `DeprecationWarning`
- Standardized env vars: `CIV6AZ_LOG_LEVEL`, `CIV6AZ_LOG_FORMAT`, `CIV6AZ_LOG_JSON`
- Removed duplicate `ColoredFormatter` and `JSONFormatter` (kept `logging_config.py` versions)
- Backward-compatible `setup_logging()` accepts deprecated `config=`, `console_output=`, `file_output=` kwargs

#### Production `print()` Cleanup

- Replaced `print()` with `logger.info()` in 5 production modules (evaluator.py, reports.py, diversity.py, entrypoint.py, analysis.py)
- CLI modules (`cli.py`, `lifecycle_cli.py`) retain `print()` — intentional CLI output

#### Mypy Incremental Strictness

- Added `disallow_untyped_defs = true` + `disallow_incomplete_defs = true` for 4 packages:
  - `alpha_zero.core.*`, `alpha_zero.training.*`, `alpha_zero.tournament.*`, `alpha_zero.pbt.*`
- 0 new `no-untyped-def` errors (packages were already well-typed)

#### CI Hardening

- Pinned tool versions: `ruff==0.8.0`, `mypy==1.13.0`, `bandit==1.8.0`
- Added `ruff format --check alpha_zero/` to lint job
- Bandit now enforced (removed `|| true`): `--severity-level high --confidence-level high`
- Added `benchmark` pytest marker to `pyproject.toml`

#### Edge Case Tests (16 new tests)

- `tests/unit/test_mcts_edge_cases.py` — 4 tests (single valid action, extreme values, zero input, batch size one)
- `tests/unit/test_buffer_edge_cases.py` — 4 tests (empty buffer, overflow, concurrent access, zero batch size)
- `tests/unit/test_training_safeguards.py` — 4 edge case tests (NaN+grad, inf loss, negative loss, small gradient)
- `tests/unit/test_tournament_orchestrator.py` — 4 edge case tests (single player, two players, extreme ELO, all draws)

#### Version & Documentation

- Bumped version: `0.8.0` → `0.9.0`
- Updated MEMORY.md with Phase 11 status

---

### Added — Phases 8-10: Training Safeguards, MuZero Integration & Tournament System

#### Phase 8: Training Validation & Safeguards

##### Training Safeguards (`alpha_zero/training/training_safeguards.py`) — NEW

- **TrainingSafeguard**: Unified training health monitor wired into orchestrators
  - `check_step(loss, grad_norm, step)` — Runs all checks, returns `SafeguardReport`
  - NaN detection with configurable consecutive threshold (`max_consecutive_nan_steps`)
  - Loss explosion detection via rolling baseline comparison (`loss_explosion_threshold`)
  - Gradient health monitoring: NORMAL, HIGH, EXPLODING status levels
  - Memory pressure detection via existing `MemoryGuard` integration
  - Checkpoint validation: tensor shape, dtype, NaN presence verification
  - Automated intervention recommendations: REDUCE_LR, ROLLBACK, REDUCE_BATCH_SIZE, EARLY_STOP
- **TrainingSafeguardConfig**: Fully configurable with `to_dict()`/`from_dict()` serialization
- **SafeguardReport**, **Intervention**, **GradientStatus**, **InterventionAction** dataclasses

##### Training Reports (`alpha_zero/training/training_report.py`) — NEW

- **TrainingReport**: Periodic training report generation at configurable intervals
  - `record_step()` / `generate_report()` / `to_wandb_dict()` pipeline
  - Computes mean/min/max loss, gradient norms, throughput (steps/sec)
  - Includes safeguard events triggered during interval
- **TrainingReportConfig**, **TrainingReportData** dataclasses

##### Orchestrator Integration

- **TrainingOrchestrator**: Added `set_training_safeguard()` setter for backwards compatibility
  - Safeguard checks after each training step in `_train_epochs()`
  - NaN triggers rollback to last checkpoint + LR reduction
  - Loss explosion triggers LR reduction by factor 0.5
  - Memory pressure triggers batch size reduction via `MemoryGuard`
- **PBTOrchestrator**: Added `training_safeguard_config` keyword-only param
  - Per-agent safeguard creation, events logged to W&B

#### Phase 9: MuZero Integration Bridge

##### MuZero Training Bridge (`alpha_zero/training/muzero_integration.py`) — NEW

- **MuZeroTrainingBridge**: High-level interface connecting MuZero components to orchestrators
  - `create_network()`, `create_trainer()`, `create_mcts()` — Factory methods
  - `selfplay_step()` — Self-play via MuZeroMCTS (no env cloning needed)
  - `training_step()` — Wraps `MuZeroTrainer.train_step()` with metric extraction
  - `to_training_config()` — Converts integration config to `MuZeroTrainingConfig`
- **MuZeroIntegrationConfig**: Env-var configurable (`CIV6AZ_MUZERO_*` prefix)
  - `from_env()`, `from_yaml()`, `from_dict()`, `to_yaml()` serialization

##### MuZero PBT Hyperparameters (`alpha_zero/pbt/muzero_hyperparams.py`) — NEW

- `create_muzero_hyperparameter_space()` — PBT-compatible hyperparameter space
- `merge_with_base_space()` — Combines MuZero params with existing AlphaZero space

##### Orchestrator Integration

- **TrainingOrchestrator**: Added `set_muzero_bridge()` setter, `training_mode` dispatch
  - Default `training_mode="alphazero"` preserves existing behavior
- **PBTOrchestrator**: Added `muzero_config` keyword-only param

##### Configuration

- `configs/muzero_pbt.yaml` — MuZero PBT config (population_size=6, mutation_strength=0.15)

#### Phase 10: Tournament & Matchmaking System

##### Tournament Orchestrator (`alpha_zero/tournament/orchestrator.py`) — NEW

- **TournamentOrchestrator**: Bracket generation, match execution, standings
  - Formats: `round_robin`, `single_elimination`, `swiss`
  - Integrates with existing `ELORatingSystem`, `MatchMaker`, `MatchHistory`
- **TournamentFormat** enum, **Bracket**, **Matchup**, **PlayerStanding**, **TournamentResult**

##### Tournament Analysis (`alpha_zero/tournament/analysis.py`) — NEW

- **TournamentAnalyzer**: Post-tournament analytics
  - Head-to-head matrix, player trends, meta-analysis, upset detection
  - Cross-generation strength comparison, JSON/markdown report export

##### Tournament W&B Dashboards (`alpha_zero/tournament/wandb_dashboards.py`) — NEW

- **TournamentWandbLogger**: `tournament/` namespaced W&B metrics
  - Match results, round summaries, ELO leaderboard, head-to-head heatmap, ELO history

##### PBT Integration

- **PBTOrchestrator**: Added `tournament_interval` and `tournament_games_per_match` params
  - `_run_tournament_evaluation()` — Runs at configured intervals, logs to W&B

##### Configuration

- `configs/tournament.yaml` — Tournament config (format, ELO, matchmaking, analysis, baselines)

#### Test Suite (234 new tests, 495 total Phase 7-10)

- `tests/unit/test_training_safeguards.py` — 56 tests
- `tests/unit/test_training_report.py` — 16 tests
- `tests/integration/test_safeguard_integration.py` — 9 tests
- `tests/unit/test_muzero_integration.py` — 37 tests
- `tests/unit/test_muzero_hyperparams.py` — 32 tests
- `tests/unit/test_tournament_orchestrator.py` — 33 tests
- `tests/unit/test_tournament_analysis.py` — 15 tests
- `tests/unit/test_tournament_wandb_dashboards.py` — 15 tests

### Changed

- `.gitignore` — Added tournament DB, tournament reports, verify_ruff.py patterns
- `alpha_zero/training/__init__.py` — Added Phase 8-9 exports
- `alpha_zero/pbt/__init__.py` — Added Phase 9 exports
- `alpha_zero/tournament/__init__.py` — Added Phase 10 exports
- All new modules use graceful degradation (`try/except ImportError` with `_AVAILABLE` flags)

---

## [0.8.0] — 2026-02-08

### Added — Phase 7: Production Scaling & Training Validation

#### W&B Population Dashboards

- `WandbLogger.log_population_stats()` — Logs `pbt/` namespaced metrics (ELO, fitness, mutations) per generation
- `WandbLogger.define_pbt_charts()` — Registers W&B metric axes with summary types (max, min, last, sum)
- Per-agent ELO tracking via `pbt/agent/{agent_id}/elo` metrics
- Mutation event tables logged via `WandbLogger.log_table()`

#### GCS Checkpoint Rotation

- `PBTOrchestrator._rotate_checkpoints()` — Manifest-based checkpoint pruning in GCS
- Configurable `checkpoint_retention_generations` (default: 5, 0=unlimited)
- Manifest stored at `{prefix}/checkpoint_manifest.json` mapping generations to blob paths
- Graceful error handling — rotation failures never crash the main loop

#### GPU Quota Guard

- `PBTOrchestrator._check_quota()` — Queries active Vertex AI jobs and counts GPUs
- `PBTOrchestrator._wait_for_quota()` — Exponential backoff polling (60s→300s cap, 1800s max)
- Configurable via `CIV6AZ_GPU_QUOTA_LIMIT` and `CIV6AZ_QUOTA_WAIT_MAX_SECONDS` env vars
- Optimistic fallback on API errors (returns `True` on failure)

#### Baseline Benchmarking

- `PBTEvaluator.run_baseline_benchmarks()` — Runs population agents vs baseline agents at configurable intervals
- `EvaluationReport.baseline_results` field for storing benchmark match results
- Baselines do NOT affect ELO ratings — serves as absolute performance anchor
- Configurable via `baseline_interval` (default: 5, 0=disabled) and `baseline_agents` list

#### Dynamic Evaluation Strategy Switch

- `PBTOrchestrator._maybe_switch_strategy()` — Switches from `round_robin` to `top_k_vs_best` at configurable generation
- `evaluation_strategy_switch_gen` config field (default: 0 = never switch)
- Reduces evaluation cost as population matures

#### PBTConfig Enhancements

- 4 new fields: `baseline_interval`, `baseline_agents`, `checkpoint_retention_generations`, `evaluation_strategy_switch_gen`
- Full validation (`>= 0` checks), `to_dict()`/`from_dict()` serialization, YAML round-trip support
- Backwards compatible — all fields have defaults, existing configs unchanged

#### Production Configuration

- `configs/pbt_prod.yaml` — Production PBT config with GumbelMCTS-tuned hyperparameter ranges
  - `population_size: 8`, `evaluation_strategy_switch_gen: 11`, `baseline_interval: 5`
  - Full hyperparameter search space (learning_rate, c_puct, num_simulations, batch_size, etc.)

#### Test Suite (279 PBT tests passing)

- `tests/unit/test_pbt_dashboarding.py` — 14 tests for W&B population dashboard methods
- `tests/integration/test_production_resilience.py` — 18 tests for checkpoint rotation, quota guard, strategy switch, baseline benchmarks
- `tests/unit/test_pbt_config.py` — 12 new tests for Phase 7 config fields
- `tests/unit/test_pbt_evaluator.py` — 8 new tests for baseline benchmarking
- Fixed pre-existing `test_pbt_orchestrator.py` bugs (invalid VertexEvaluationJob patch, missing arena runner mock)

### Fixed

- `pbt_orchestrator.py` — Lambda keyword arg mismatch in `_run_evaluation_phase` fallback arena runner
- `pbt_orchestrator.py` — Pre-existing trailing whitespace lint issue in `_local_arena_runner`
- `test_pbt_orchestrator.py` — Removed invalid `VertexEvaluationJob` patch, added mock arena runner and `checkpoints_prefix` mock

### Added — Comprehensive Test Infrastructure & CI/CD (Phases 1-6)

#### Phase 1: Test Coverage Hardening

- `tests/sanity/test_import_sanity.py` — dynamic import verification for all `alpha_zero` submodules
- `tests/security/test_security_sanity.py` — secret scanning, `.gitignore`/`.dockerignore` validation
- Coverage threshold raised in `pyproject.toml` and CI configuration

#### Phase 2: CI/CD Pipeline Enhancements

- `.github/workflows/release.yml` — automated changelog generation and GitHub releases
- `.env.template` — environment variable documentation for W&B, GCP, and training config

#### Phase 3: GCP E2E Validation

- `tests/e2e/test_gcs_live.py` — live GCS storage operations (upload/download roundtrip, JSON, large payloads)
- `tests/e2e/test_vertex_submission.py` — Vertex AI job submission dry-run validation

#### Phase 4: Local Training Smoke Tests

- `tests/e2e/test_local_training_smoke.py` — end-to-end pipeline validation (self-play → training → evaluation)

#### Phase 5: Distributed Training Dry-Run

- `tests/integration/test_distributed_coordination.py` — multi-worker coordination simulation
- `tests/integration/test_preemption_recovery.py` — Spot VM preemption and checkpoint recovery

#### Phase 6: PBT Optimization & Evaluation

- `configs/pbt_config.yaml` — production PBT configuration with hyperparameter search spaces
- `tests/integration/test_pbt_lifecycle.py` — population lifecycle, exploitation, exploration, mutation tests
- `.agent/workflows/pbt-launch.md` — PBT launch workflow

#### Cross-Cutting

- `NEXT_STEPS.md` — comprehensive 6-phase development roadmap
- Vertex AI smoke config templates (`configs/vertex_selfplay_smoke.yaml`, `configs/vertex_training_smoke.yaml`)
- Sanitized W&B API key handling in config templates

### Changed

- `.gitignore` — added patterns for local config overrides, AI coding assistant directories
- Updated C4 architecture roadmap to reflect completed GCP and CI/CD phases
- Updated README test categories and project structure

### Fixed

- CI/CD pipeline stability improvements across all test tiers
- Vertex AI pipeline fixes (PR #34): resolved 3 CI failures
- Cost optimization (PR #29): addressed Gemini and Copilot review issues

---

## [Historical — pre-0.8.0 notes]

### Added

#### Cloud Training Enhancements (Phase 5)

- **Multi-GPU Training Support**: Implemented `DistributedDataParallel` (DDP) in `alpha_zero/cloud/gcp/training_worker.py`
  - Automatic `torchrun` execution for multi-accelerator jobs via `VertexTrainingJob`
  - Efficient `DistributedSampler` for data sharding
  - Rank-0 only logging and checkpointing
- **Training Validation Infrastructure**: Added `configs/vertex_orchestrator_smoke.yaml` for multi-iteration loop validation
- **DDP Test Suite**: Added `tests/cloud/unit/test_training_worker.py` and updated `test_vertex_jobs.py`

#### GCP Vertex AI Production Pipeline

End-to-end cloud training on Vertex AI with GumbelMCTS, model evaluation, W&B tracking, and opt-in curriculum/reward shaping. Successfully validated with a 3-phase cloud run (selfplay, training, evaluation) completing in 17 minutes.

##### MCTS Factory (`alpha_zero/core/mcts_factory.py`) — NEW

- `create_mcts()` factory function for instantiating any MCTS variant by name
- Supports `"civ6"` (standard), `"gumbel"` (5-50x faster), and `"muzero"` (future)
- Variant-specific config defaults (200 sims for civ6, 16 for gumbel, 50 for muzero)
- Pass-through kwargs for variant-specific settings (e.g., `num_sampled_actions`)

##### Evaluation Worker (`alpha_zero/cloud/gcp/evaluation_worker.py`) — NEW

- Model arena: plays new model vs. old model to measure improvement
- Alternates starting player each game for fairness
- Temperature=0 (greedy) play for evaluation consistency
- Results saved as JSON to GCS (`gs://{bucket}/evaluations/iter_{N}/results.json`)
- Win rate threshold gate for model acceptance/rejection

##### Vertex AI Orchestrator (`alpha_zero/cloud/gcp/vertex_orchestrator.py`) — NEW

- 3-phase pipeline: selfplay → training → evaluation (with model gate)
- CLI-driven with `--mcts_type`, `--evaluation_games`, `--curriculum`, `--reward_shaping`
- Dry-run mode for local validation without GCS/Vertex AI
- Curriculum learning integration via `CurriculumManager`
- W&B metrics passthrough to containers

##### Container Infrastructure — NEW

- `Dockerfile`: PyTorch 2.1 + CUDA 12.1 base, slim dependencies
- `.dockerignore`: Excludes tests, docs, data, IDE files
- `requirements-container.txt`: Minimal deps (torch, numpy, gymnasium, wandb, GCP)
- `scripts/build_container.sh`: Build and push script for GCR
- `alpha_zero/cloud/gcp/entrypoint.py`: Routes `--mode=selfplay|training|evaluation`

##### Vertex AI Job Wrappers (`alpha_zero/cloud/gcp/vertex_jobs.py`)

- `VertexEvaluationJob`: CPU-only evaluation jobs (n1-standard-4, no GPU)
- `_wandb_env_vars()` helper: Filters empty values (Vertex AI rejects empty env vars)
- W&B env var passthrough to selfplay and training containers

##### Self-Play Worker Enhancements (`alpha_zero/cloud/gcp/selfplay_worker.py`)

- GumbelMCTS support via `--mcts_type=gumbel` (~13x speedup over Civ6MCTS)
- W&B logging: per-game metrics and aggregate selfplay stats
- Opt-in reward shaping via `--reward_shaping` and `--reward_scale`
- Automatic noise control: Gumbel provides its own stochasticity

##### Training Worker Enhancements (`alpha_zero/cloud/gcp/training_worker.py`)

- W&B logging for per-epoch training metrics
- Board size and action space CLI args for multi-resolution support

##### Configuration (`alpha_zero/cloud/gcp/config.py`)

- `DEFAULT_GPU_COSTS` dict: Centralized GPU pricing (T4, L4, V100, A100 on-demand/spot)
- `get_gpu_costs()`: Env-var overridable GPU costs (`CIV6AZ_GPU_COST_*`)
- `SelfPlayWorkerConfig` / `TrainingWorkerConfig` extensions for MCTS/W&B settings

##### GPU Pricing Centralization

- `gpu_scheduler.py`, `cost_optimization.py`, `cost_monitor.py`: All use `get_gpu_costs()` from config
- Override any GPU price via `CIV6AZ_GPU_COST_T4`, `CIV6AZ_GPU_COST_V100`, etc.

##### Preemption Handler Fixes (`alpha_zero/cloud/gcp/preemption_handler.py`)

- Fixed 3 broken GCS method calls to use `self.gcs_storage.backend.*` API
- Added `_upload_to_gcs()`, `_download_from_gcs()`, `_delete_from_gcs()` helpers

##### `.env.template` Updates

- Added GCP/Vertex AI configuration section (project, region, bucket, container image)
- Added MCTS configuration (type, simulations)
- Added GPU pricing overrides with defaults
- Added cost budget settings

##### Test Suite (50 new tests)

- `tests/unit/test_mcts_factory.py`: 19 tests (type dispatch, config, functional)
- `tests/cloud/unit/test_evaluation_worker.py`: 16 tests (arena, GCS, Vertex jobs)
- `tests/cloud/unit/test_orchestrator_pipeline.py`: 15 tests (phases, args, GPU config)

### Fixed

- Removed unused `numpy` imports from evaluation_worker.py and selfplay_worker.py
- Fixed `enhanced_rewards` import path: `alpha_zero.utils` not `alpha_zero.core`
- Fixed unused `stage` variable in vertex_orchestrator.py
- Removed dead `get_output_model_version()` method from vertex_jobs.py
- Removed empty `TYPE_CHECKING` block from vertex_jobs.py
- Fixed `dict()` → `{}` literal in evaluation_worker.py

---

#### Phase 5.4: Cost Estimator & Robust Preemption (Finalization)

- **`CostEstimator` (`alpha_zero/cloud/gcp/cost.py`)**:
  - Real-time job cost estimation based on machine type and accelerator count.
  - Integration with `vertex_orchestrator.py` for cost visibility in logs.
- **Robust Preemption Handling**:
  - `SignalHandler` in `training_worker.py` for graceful `SIGTERM` handling.
  - Immediate checkpoint saving upon preemption signal.
- **Unified Dashboard**:
  - `configs/wandb_dashboard.json`: Comprehensive W&B dashboard template.

#### Phase 5.3: Cost Optimization for GCP Cloud Training

A comprehensive cost optimization system targeting 60-80% cost savings through spot VMs, dynamic GPU scheduling, auto-stop idle instances, and risk mitigation systems.

##### Cost Monitoring & Budget Enforcement (`alpha_zero/cloud/gcp/cost_monitor.py`)

- **CostMonitorConfig**: Configurable budget limits with environment variables (`CIV6AZ_COST_*`)
  - Daily and total budget limits in USD
  - Alert thresholds (warning at 80%, critical at 95%)
  - Check interval configuration
- **CostMonitor**: Real-time cost tracking and budget enforcement
  - GPU pricing estimates for T4, V100, P100, A100, L4
  - Alert callbacks for budget thresholds
  - Background monitoring thread
  - `can_afford()` for budget checks before launching jobs
- **Exceptions**: `BudgetExceededError` for budget limit handling

##### Dynamic GPU Scheduler (`alpha_zero/cloud/gcp/gpu_scheduler.py`)

- **GPUSchedulerConfig**: Training phase-aware GPU selection
  - Phase thresholds: Early (0-50%), Middle (50-80%), Late (80-90%), Final (90-100%)
  - Configurable GPU mappings per phase
  - Spot VM preference settings
- **DynamicGPUScheduler**: T4 → V100 upgrade strategy
  - Uses cheaper T4 GPUs for early/middle training phases
  - Automatically upgrades to V100 for final phase precision
  - Budget-aware selection with cost monitor integration
  - 42 unit tests

##### Preemption Handler (`alpha_zero/cloud/gcp/preemption_handler.py`)

- **PreemptionHandlerConfig**: Checkpoint and retry settings
  - 5-minute checkpoint intervals (configurable)
  - Exponential backoff with max 5 retries
  - GCS storage integration
- **PreemptionHandler**: Spot VM preemption recovery
  - SIGTERM signal handling for graceful shutdown
  - Automatic periodic checkpointing
  - Resume state persistence to GCS
  - Checkpoint callbacks for integration
- **Exceptions**: Enhanced `QuotaExceededError` with fallback configs

##### Idle Instance Manager (`alpha_zero/cloud/gcp/idle_manager.py`)

- **IdleInstanceConfig**: Idle detection settings
  - Configurable idle threshold (default 15 minutes)
  - GPU utilization threshold (default 10%)
  - Per-job-type policies (selfplay, training, evaluation)
  - Grace period before shutdown
- **IdleInstanceManager**: Auto-stop idle instances
  - Job registration and activity tracking
  - Idle detection by time and GPU utilization
  - Checkpoint-before-stop logic
  - Warning and stop callbacks
- **Exceptions**: `IdleTimeoutError` for recoverable shutdowns

##### Quota Manager (`alpha_zero/cloud/gcp/quota_manager.py`)

- **QuotaManagerConfig**: Quota tracking settings
  - Warning/critical thresholds (70%/90%)
  - Cache TTL for API responses
  - Fallback strategies configuration
- **QuotaManager**: GCP quota management and fallback
  - Quota usage tracking with caching
  - Fallback strategies: alternative GPUs, regions, spot VMs
  - Quota exhaustion prediction
  - Warning and exhaustion callbacks

##### Memory Guard (`alpha_zero/utils/memory_guard.py`)

- **MemoryGuardConfig**: Memory protection settings
  - Warning/critical/OOM thresholds (70%/85%/95%)
  - Batch reduction factor and minimum batch size
  - Gradient checkpointing settings
- **MemoryGuard**: GPU/CPU memory protection
  - Real-time memory monitoring (PyTorch CUDA + psutil)
  - Automatic batch size reduction on memory pressure
  - Gradient checkpointing activation
  - OOM prevention with garbage collection

##### Convergence Monitor (`alpha_zero/training/convergence_monitor.py`)

- **ConvergenceMonitorConfig**: Training monitoring settings
  - Window size for trend analysis
  - Stall detection threshold
  - Improvement thresholds
- **ConvergenceMonitor**: Training stall detection
  - Status tracking: IMPROVING, STABLE, SLOWING, STALLED, DIVERGING
  - PBT mutation recommendations
  - Curriculum advancement/retreat recommendations
  - Learning rate reduction suggestions

##### Bridge Health Checker (`alpha_zero/bridge/health_checker.py`)

- **BridgeHealthConfig**: Health monitoring settings
  - Check interval and timeout configuration
  - Circuit breaker thresholds
  - Exponential backoff settings
- **GameBridgeHealthChecker**: Resilient bridge communication
  - Circuit breaker pattern (CLOSED → OPEN → HALF_OPEN)
  - Exponential backoff retry logic
  - Health status: HEALTHY, DEGRADED, UNHEALTHY
  - Operation timeout handling
- **Exceptions**: `CircuitBreakerOpenError`, `OperationTimeoutError`

##### Unified Cost Optimization Manager (`alpha_zero/cloud/gcp/cost_optimization.py`)

- **CostOptimizationConfig**: Unified configuration
  - Combines all component configs
  - Environment variable support (`CIV6AZ_COST_OPT_*`)
  - YAML serialization
- **CostOptimizationManager**: Single interface for cost optimization
  - Coordinates all cost optimization components
  - `get_optimized_job_config()`: Returns optimal GPU/spot/region config
  - `get_savings_report()`: Comprehensive savings tracking
  - Job lifecycle management (start, activity, end)
  - Graceful initialization and shutdown

##### Test Suite (264 new tests)

- `tests/cloud/unit/test_cost_monitor.py`: Cost monitoring tests (42 tests)
- `tests/cloud/unit/test_gpu_scheduler.py`: GPU scheduler tests (39 tests)
- `tests/cloud/unit/test_preemption_handler.py`: Preemption tests (43 tests)
- `tests/cloud/unit/test_idle_manager.py`: Idle management tests (46 tests)
- `tests/unit/test_bridge_health.py`: Health checker tests (53 tests)
- All tests pass with comprehensive coverage

##### Configuration Pattern

All components follow consistent configuration patterns:

- Dataclass-based configs with validation
- Environment variable support with `CIV6AZ_` prefix
- YAML file loading support
- `from_dict()` and `to_dict()` serialization
- Thread-safe implementations with proper locking

#### Phase 4.1: Model Evaluation Framework

A comprehensive model evaluation system for measuring trained model performance against configurable baselines.

##### Evaluation Module (`alpha_zero/evaluation/`)

- **EvaluationConfig** (`config.py`): Unified configuration for evaluation
  - Experiment naming and output directory configuration
  - Board size and max turns settings
  - ELO rating integration settings
  - Environment variable support (`CIV6AZ_EVAL_*` prefix)

- **BaselineConfig** (`config.py`): Configuration for baseline opponents
  - Support for RANDOM, HEURISTIC, and NEURAL_NETWORK baseline types
  - Per-baseline game count and weight configuration
  - HeuristicWeights for customizable heuristic behavior

- **DiversityConfig** (`config.py`): Diversity tracking configuration
  - Opening move tracking with configurable depth
  - Game length distribution analysis

- **BaselinePlayer** (`baselines.py`): Protocol and implementations
  - RandomPlayer: Uniform random action selection with seeding
  - HeuristicPlayer: Configurable weighted heuristic evaluation
  - NeuralNetworkPlayer: Model checkpoint loading with optional MCTS
  - BaselineFactory: Factory pattern for baseline creation

- **ModelEvaluator** (`evaluator.py`): Main evaluation orchestrator
  - Integration with existing ELORatingSystem from tournament/elo.py
  - GameResult and EvaluationResult dataclasses
  - play_game(), evaluate_against_baseline(), evaluate_model() methods

- **DiversityTracker** (`diversity.py`): Game diversity analysis
  - Opening sequence tracking with entropy calculation
  - Game length statistics (mean, std, min, max)
  - Baseline-specific diversity breakdowns

- **ReportGenerator** (`reports.py`): Multi-format report generation
  - EvaluationReport dataclass with full evaluation results
  - JSON export with to_json() method
  - Markdown export with to_markdown() method

##### Evaluation Test Suite (62 new tests)

- `tests/unit/test_evaluation/test_config.py`: Configuration validation (10 tests)
- `tests/unit/test_evaluation/test_baselines.py`: Baseline player tests (15 tests)
- `tests/unit/test_evaluation/test_diversity.py`: Diversity tracking tests (12 tests)
- `tests/unit/test_evaluation/test_evaluator.py`: Evaluator tests (14 tests)
- `tests/unit/test_evaluation/test_reports.py`: Report generation tests (11 tests)
- `tests/integration/test_evaluation_pipeline.py`: Integration tests (11 tests)

##### Evaluation Configuration (`configs/evaluation.yaml`)

- Complete YAML configuration template
- Random and heuristic baseline definitions
- Diversity tracking settings
- ELO integration settings

#### Phase 4.2: PBT Enhancements

Enhanced Population-Based Training with temperature scheduling and crossover mutations.

##### Temperature Schedule (`alpha_zero/pbt/config.py`)

- **HyperparameterSpace** enhancements:
  - temperature_initial: Starting temperature for exploration
  - temperature_final: Ending temperature for exploitation
  - temperature_decay_steps: Steps over which temperature decays
  - Updated get_all_params() and serialization methods

##### Crossover Mutation (`alpha_zero/pbt/mutations.py`)

- **CrossoverMutation** class:
  - BLX-alpha blending crossover (default α=0.5)
  - Simulated Binary Crossover (SBX) with η=20
  - Uniform crossover with 50% probability
  - Automatic fallback to perturbation without parent

- **MutationOperator** enhancements:
  - CROSSOVER strategy in MutationStrategy enum
  - set_crossover_parent() method for parent injection
  - Integration with existing mutation infrastructure

#### Phase 4.3: Performance Optimizations

Research-based optimizations for faster training and improved sample efficiency.

##### Optimizations Module (`alpha_zero/optimizations/`)

- **PlayoutCapRandomizer** (`playout_cap.py`): Playout cap randomization
  - Geometric, uniform, and exponential cap distributions
  - Position complexity scaling for root vs non-root nodes
  - Statistics tracking (total samples, average cap, speedup estimates)
  - Configurable min/max playouts with geometric_p parameter

- **PolicyTargetPruner** (`policy_pruning.py`): Policy target pruning
  - Top-k preservation for important actions
  - Minimum probability threshold filtering
  - Maximum actions limiting
  - Entropy-based dynamic thresholding
  - Action reduction statistics tracking

- **CyclicLRScheduler** (`cyclic_lr.py`): Cyclic learning rate schedules
  - Five schedule types: triangular, triangular2, exp_range, cosine_annealing, warm_restarts
  - Momentum cycling with base_momentum and max_momentum
  - Warmup steps support
  - Iteration tracking and state serialization

- **AuxiliaryTargetGenerator** (`auxiliary_targets.py`): Auxiliary policy targets
  - Attention target generation from board positions
  - Opponent modeling for predicting opponent moves
  - Game phase prediction (early/mid/late classification)
  - Future value prediction for N-step lookahead
  - AuxiliaryLossCalculator for weighted loss computation

- **PerformanceOptimizationsConfig** (`config.py`): Unified configuration
  - Enable flags for each optimization type
  - Nested configs for all optimization parameters
  - fast_preset() and quality_preset() factory methods
  - YAML serialization and environment variable support

##### Optimizations Test Suite (148 new tests)

- `tests/unit/test_optimizations/test_playout_cap.py`: Playout cap tests (26 tests)
- `tests/unit/test_optimizations/test_policy_pruning.py`: Policy pruning tests (24 tests)
- `tests/unit/test_optimizations/test_cyclic_lr.py`: Cyclic LR tests (30 tests)
- `tests/unit/test_optimizations/test_auxiliary_targets.py`: Auxiliary targets tests (51 tests)
- `tests/unit/test_optimizations/test_config.py`: Config tests (17 tests)
- `tests/integration/test_optimizations_integration.py`: Integration tests (17 tests)

##### Optimizations Configuration (`configs/optimizations.yaml`)

- Complete YAML configuration template
- Playout cap settings with distribution parameters
- Policy pruning thresholds
- Cyclic LR schedule configuration
- Auxiliary target weights

#### Real Civ6 Bridge System

A complete bridge system enabling the AlphaZero agent to play actual Civilization VI through file-based IPC.

##### Python Bridge (`alpha_zero/bridge/`)

- **config.py**: `BridgeConfig` dataclass with validation
  - Communication directory configuration
  - Polling intervals, timeouts, retry settings
  - Map size configurations for coordinate scaling
  - Environment variable support (`CIV6_BRIDGE_*`)
- **protocol.py**: Message types and JSON schemas
  - `GameStateData`, `UnitData`, `CityData`, `TileData` for state representation
  - `LuaCommand`, `CommandMessage`, `AckMessage` for action communication
  - `LegalAction` for action masking
  - Serialization/deserialization with validation
- **file_bridge.py**: Async file-based IPC
  - `FileBridge`: Polls state.json, writes commands.json, reads ack.json
  - Heartbeat monitoring for connection health
  - Automatic retry with exponential backoff
  - `MockFileBridge` for testing without real files
- **state_converter.py**: State format transformation
  - Converts Civ6 Lua JSON to encoder-compatible dict
  - Coordinate scaling from Civ6 map to 16x16 board
  - Terrain, unit, city type mappings
  - Legal action preservation
- **action_converter.py**: Action index to Lua command
  - Maps ~483K hierarchical actions to `LuaCommand`
  - Action mask generation from legal actions
  - Validation with detailed error reporting

##### Gymnasium Environment (`alpha_zero/envs/real_civ6_env.py`)

- **RealCiv6Env**: Full Gymnasium-compliant environment
  - Dict observation space: spatial (84, 16, 16), vector (512,), action_mask
  - Discrete action space from hierarchical action encoding
  - Async bridge communication with configurable timeouts
- **MockCiv6Env**: Testing environment
  - Built-in mock state generation
  - No file I/O required
  - Compatible with all training code

##### Game Interface (`alpha_zero/interfaces/civ6_interface.py`)

- **Civ6Interface**: Implements `BaseGameInterface`
  - `connect()`, `disconnect()` for session management
  - `reset()`, `step()` for game control
  - `get_observation()`, `get_valid_actions()` for state access
  - `save_state()`, `load_state()` for checkpointing
  - Registered as "civ6" backend with `GameAdapter`

##### Civilization VI Lua Mod (`mod/AlphaZeroAI/`)

- **AlphaZeroAI.modinfo**: Mod metadata and configuration
  - File references and dependencies
  - Action criteria for enabling AI control
- **Config.lua**: Centralized configuration management
  - Communication directory, file names
  - Polling intervals, feature flags
  - Dynamic configuration overrides
- **Logger.lua**: Logging system
  - Log levels: DEBUG, INFO, WARN, ERROR
  - Console and file output
  - Scoped loggers per module
- **JsonEncoder.lua**: Pure Lua JSON encoder/decoder
  - No external dependencies (Civ6 Lua is sandboxed)
  - Handles all JSON types, escaping, unicode
- **FileIO.lua**: File operations
  - Read/write with error handling
  - Change tracking for efficient updates
  - Heartbeat, state, command, ack file management
- **StateExporter.lua**: Game state serialization
  - Map tiles with terrain, features, resources
  - Units with full stats and capabilities
  - Cities with production, buildings, population
  - Legal actions enumeration
- **ActionExecutor.lua**: Command execution
  - Unit actions: move, attack, fortify, sleep, etc.
  - City actions: production, purchase
  - Research: technology and civic selection
  - Validation and error reporting
- **Main.lua**: Entry point and orchestration
  - Event handlers for turn start/end
  - Command polling loop
  - Acknowledgment writing

##### Test Suite

- **tests/unit/test_bridge.py**: 93 unit tests for bridge components
- **tests/unit/test_state_converter.py**: State conversion tests
- **tests/unit/test_action_converter.py**: Action conversion tests
- **tests/integration/test_bridge_integration.py**: End-to-end pipeline tests
- **tests/integration/test_real_civ6_env.py**: Environment integration tests
- **tests/fixtures/game_states/**: Sample JSON fixtures
  - `turn_1_start.json`: Initial game state
  - `turn_10_mid.json`: Mid-game with units and cities
  - `turn_50_combat.json`: Combat scenario

#### Phase 4: Unified Training Orchestrator

A single, configurable entry point for full AlphaZero training with integrated self-play, MCTS, neural networks, reward shaping, curriculum learning, and comprehensive logging.

##### Core Orchestrator Module (`alpha_zero/orchestrator/`)

- **OrchestratorConfig** (`config.py`): Unified configuration system
  - YAML-based configuration with environment variable overrides (`CIV6AZ_` prefix)
  - Preset loading: `fast`, `balanced`, `production`
  - Full validation with warnings for invalid combinations
  - Nested configs for environment, network, MCTS, training, rewards, curriculum

- **TrainingOrchestrator** (`orchestrator.py`): Main training loop controller
  - Single entry point replacing multiple training scripts
  - Integrated self-play with MCTS-guided game generation
  - Automatic curriculum stage progression
  - Periodic evaluation and checkpointing
  - Graceful shutdown with signal handlers (SIGINT, SIGTERM)
  - Resume from checkpoint support

- **HyperparameterScheduler** (`scheduler.py`): Dynamic hyperparameter control
  - Six schedule types: constant, linear, cosine, step, warmup_cosine, exponential
  - Learning rate, batch size, temperature, and exploration scheduling
  - Step-based progression with configurable decay

- **CheckpointManager** (`checkpointer.py`): Model persistence
  - Automatic checkpoint rotation (configurable retention)
  - Best model tracking by win rate
  - Full training state save/resume
  - JSON metadata for checkpoint history

- **PaddedEnvironmentWrapper**: Curriculum board size handling
  - Pads observations for smaller curriculum boards to network's expected size
  - Consistent interface across all board sizes
  - Proper cloning support for MCTS simulations

##### Component Factories (`alpha_zero/utils/factories.py`)

- `create_network()`: Neural network instantiation with board/action size config
- `create_mcts()`: MCTS with optional SimpleMCTS fallback
- `create_environment()`: Environment creation with override support
- `create_reward_shaper()`: Reward shaping initialization
- `create_curriculum_manager()`: Curriculum system setup
- `create_replay_buffer()`: Experience replay initialization
- `create_wandb_logger()`: W&B logging setup

##### CLI Entry Point (`alpha_zero/orchestrator/__main__.py`)

- `python -m alpha_zero.orchestrator` command
- Preset selection: `--preset fast|balanced|production`
- Custom config: `--config path/to/config.yaml`
- Dry run mode: `--dry_run`
- Resume support: `--resume`

##### Configuration Files

- `configs/orchestrator.yaml`: Master configuration template
- `configs/orchestrator_fast.yaml`: Fast testing preset (6x6 board, 10 iterations)
- `configs/orchestrator_production.yaml`: Production training settings

#### RAG (Retrieval-Augmented Generation) Integration

A comprehensive RAG system for enhancing agent decision-making with external knowledge retrieval.

##### Configuration Module (`alpha_zero/rag/config/settings.py`)

- **VectorStoreConfig**: Vector database configuration
  - Support for Memory, ChromaDB, FAISS, and Pinecone backends
  - Configurable dimensions, distance metrics, and collection names
- **EmbeddingConfig**: Embedding model configuration
  - Support for OpenAI, Sentence Transformers, and Local embeddings
  - Batch size and dimension configuration
- **ProcessorConfig**: Text processing configuration
  - Chunk size and overlap settings
  - Recursive text splitting parameters
- **RAGConfig**: Unified configuration with YAML serialization
  - Environment variable loading
  - Configuration validation

##### Vector Store Abstraction (`alpha_zero/rag/stores/`)

- **VectorStore Protocol**: Abstract interface for vector databases
  - Async CRUD operations (add, search, delete, get)
  - Metadata filtering support
- **MemoryVectorStore**: In-memory implementation for testing
  - Cosine similarity and Euclidean distance metrics
  - NumPy-based efficient search
- **ChromaStore**: ChromaDB integration
  - Persistent and ephemeral collection support
- **FAISSStore**: FAISS integration
  - High-performance similarity search
- **VectorStoreFactory**: Factory pattern for store creation

##### Document Processing (`alpha_zero/rag/processors/`)

- **RecursiveTextSplitter**: Intelligent text chunking
  - Configurable separators and chunk sizes
  - Overlap for context preservation
- **TextDocumentProcessor**: Document processing pipeline
  - Async file and text processing
  - Chunk metadata tracking
- **EmbeddingGenerator Protocol**: Abstract embedding interface
- **LocalEmbeddings**: Random embeddings for testing
- **OpenAIEmbeddings**: OpenAI API integration
- **SentenceTransformerEmbeddings**: Local transformer models

##### Agent Workflow Integration (`alpha_zero/rag/agents/`)

- **RAGAgentWorkflow**: Complete workflow orchestration
  - Document ingestion and indexing
  - Query processing with context retrieval
  - Hook system for extensibility
  - Step-by-step execution tracking
- **ContextBuilder**: Context assembly strategies
  - Relevance-based, recency-based, diversity-based, and hybrid strategies
  - Deduplication and character limits
- **QueryEnhancer**: Query preprocessing
  - Keyword extraction
  - Query expansion with synonyms
  - Query normalization

##### Utilities (`alpha_zero/rag/utils/`)

- **RAGLogger**: Structured logging with correlation IDs
  - Multiple output formats (JSON, text)
  - Configurable log levels
- **MetricsCollector**: Performance metrics
  - Timer, Counter, and Gauge types
  - Context manager support for timing
- **TTLCache & LRUCache**: Caching implementations
  - Time-to-live expiration
  - Size-based eviction

##### Main Pipeline (`alpha_zero/rag/pipeline.py`)

- **RAGPipeline**: Unified interface for RAG operations
  - Text and file ingestion
  - Query with context enhancement
  - Caching and metrics collection
  - Factory methods for testing configuration
  - Async context manager support

##### RAG Test Suite (100 new tests)

- `tests/unit/test_rag/test_config.py`: Configuration tests (20 tests)
- `tests/unit/test_rag/test_vector_stores.py`: Vector store tests (22 tests)
- `tests/unit/test_rag/test_processors.py`: Processor tests (25 tests)
- `tests/unit/test_rag/test_pipeline.py`: Pipeline tests (19 tests)
- `tests/integration/test_rag/test_rag_workflow.py`: Integration tests (14 tests)

##### RAG Dependencies

- `chromadb>=0.4.0`: ChromaDB vector database
- `faiss-cpu>=1.7.0`: Facebook AI Similarity Search
- `openai>=1.0.0`: OpenAI API client
- `sentence-transformers>=2.2.0`: Local embedding models
- `pinecone-client>=2.0.0` (optional): Pinecone cloud vector database

### Fixed

#### Action Mask Indexing Bug (`alpha_zero/core/civ6_actions.py`)

- Fixed critical bug where action mask indices didn't match action execution
- Changed from using global unit/city indices to player-relative indices
- Ensures valid actions map correctly to game state modifications
- Reduced average game length from 700+ steps to 70-90 steps

#### Evaluation Environment Handling

- Fixed `'MicroCivEnv' object has no attribute '_env'` error during evaluation
- Always create fresh wrapped environment for each game
- Consistent interface between self-play and evaluation

#### Value Tensor Shape Mismatch

- Fixed shape mismatch in training loss computation
- Added `value.unsqueeze(1)` for proper [batch_size, 1] shape

#### Curriculum Manager API

- Fixed `record_game(win=...)` to `record_game(won=...)` parameter name

### Changed

#### Phase 3: Enhanced Training Pipeline

A comprehensive suite of training improvements designed to accelerate learning convergence and improve agent performance.

##### Curriculum Learning System (`alpha_zero/utils/curriculum_learning.py`)

- **CurriculumStage**: Dataclass defining difficulty stages with configurable parameters
  - Board size, max turns, opponent strength, starting resources
  - Win rate thresholds for automatic promotion/demotion
  - Minimum games requirement before stage transitions
- **CurriculumManager**: Orchestrates multi-stage progression
  - Three default stages: Beginner (6x6), Intermediate (8x8), Advanced (10x10)
  - Automatic stage promotion when win rate exceeds threshold
  - Automatic demotion when win rate drops below minimum threshold
  - Stage history tracking with detailed metrics
- **AdaptiveDifficultyController**: Fine-grained difficulty adjustments within stages
  - Dynamic opponent strength scaling
  - Configurable adjustment rates and bounds

##### Potential-Based Reward Shaping (`alpha_zero/utils/enhanced_rewards.py`)

- **WinConditionEvaluator**: Multi-factor game state evaluation
  - Score advantage assessment with configurable weights
  - City count and production evaluation
  - Technology progress tracking
  - Unit strength differential calculation
- **EnhancedRewardShaper**: Policy-preserving reward augmentation
  - Potential-based shaping (guarantees optimal policy preservation)
  - Configurable gamma discount factor
  - Composite potential from multiple game state factors
  - Smooth reward signals for faster credit assignment

##### Environment Tuning (`alpha_zero/utils/environment_tuning.py`)

- **EarlyTerminationConfig**: Configurable early game termination
  - Decisive advantage detection
  - Stalemate prevention
  - Turn limit enforcement with graceful handling
- **ProductionConfig**: Accelerated production mechanics
  - Production multipliers for faster game progression
  - Growth rate adjustments
  - Research speed modifications
- **TunedEnvironmentWrapper**: Gymnasium-compliant wrapper
  - Seamless integration with existing training loops
  - Configurable through dataclass parameters
  - Observation and action space preservation

##### Training Configuration (`alpha_zero/utils/training_config_enhanced.py`)

- **ParameterSchedule**: Six schedule types for hyperparameter annealing
  - Constant: Fixed value throughout training
  - Step: Discrete value changes at specified iterations
  - Linear: Smooth linear interpolation
  - Exponential: Exponential decay/growth
  - Cosine: Cosine annealing with smooth transitions
  - Warmup-Cosine: Linear warmup followed by cosine decay
- **ResourceManager**: System resource management
  - Automatic device selection (CUDA/MPS/CPU)
  - Memory-aware batch sizing
  - Worker count optimization

##### Weights & Biases Integration (`alpha_zero/utils/wandb_logger.py`)

- **WandbConfig**: Typed configuration for W&B initialization
  - Project, entity, run name, and tags configuration
  - Mode selection (online/offline/disabled)
  - Artifact logging configuration
- **WandbLogger**: Comprehensive experiment tracking
  - `init()`: Initialize W&B run with full config
  - `log()`: Generic metric logging with step tracking
  - `log_selfplay()`: Self-play statistics (games, buffer size, samples)
  - `log_training_step()`: Training metrics (loss, policy/value loss, LR)
  - `log_evaluation()`: Evaluation results (win rate, game stats)
  - `log_model()`: Model artifact versioning with metadata
  - `summary()`: Final run summary statistics
  - `finish()`: Graceful run completion

##### Enhanced Training Orchestration (`run_enhanced_training.py`)

- **Training Presets**: Pre-configured training profiles
  - Fast: Quick iteration for development (2 iterations, 2 games)
  - Balanced: Standard training (10 iterations, 20 games)
  - Full: Production training (50 iterations, 100 games)
- **Command-Line Interface**: Full argument parsing
  - All training parameters configurable via CLI
  - W&B integration flags (`--wandb`, `--wandb-project`, `--wandb-tags`)
  - Device selection and checkpoint management
- **History Tracking**: Comprehensive training history
  - Iteration-level metrics
  - Loss tracking with component breakdown
  - Curriculum stage progression
  - Final summary statistics

##### Simplified MCTS (`alpha_zero/utils/simple_mcts.py`)

- Lightweight MCTS implementation for evaluation
- Configurable simulation count
- Temperature-based action selection
- Compatible with enhanced training pipeline

#### New Run Scripts

- `run_enhanced_training.py`: Main training orchestration with all Phase 3 features
- `run_training_wandb.py`: W&B-focused training runner
- `run_civ6_ai.py`: Simple AI evaluation runner

#### Test Suite Expansion

##### Unit Tests (14 new files)

- `tests/unit/test_curriculum_learning.py`: Curriculum stage and manager tests
- `tests/unit/test_enhanced_rewards.py`: Reward shaping validation
- `tests/unit/test_environment_tuning.py`: Environment wrapper tests
- `tests/unit/test_training_config_enhanced.py`: Parameter schedule tests
- `tests/unit/test_wandb_logger.py`: W&B logger unit tests
- `tests/unit/test_enhanced_training.py`: Training function signature tests
- `tests/unit/test_enhanced_training_wandb.py`: W&B integration unit tests
- `tests/unit/test_simple_mcts.py`: Simplified MCTS tests
- `tests/unit/test_evaluate.py`: Evaluation function tests
- `tests/unit/test_self_play.py`: Self-play generation tests
- `tests/unit/test_training_loop.py`: Training loop tests
- `tests/unit/test_replay_buffer.py`: Replay buffer tests
- `tests/unit/test_integration_components.py`: Component integration tests
- `tests/unit/test_performance.py`: Performance benchmark tests

##### Integration Tests (6 new files)

- `tests/integration/test_enhanced_training.py`: End-to-end training tests
- `tests/integration/test_enhanced_training_wandb.py`: W&B integration tests
- `tests/integration/test_training_pipeline.py`: Full pipeline tests
- `tests/integration/test_curriculum_integration.py`: Curriculum system integration
- `tests/integration/test_reward_shaping_integration.py`: Reward shaping validation
- `tests/integration/test_full_training_cycle.py`: Complete training cycle tests

#### Documentation

- `PLAN_IMPROVE_LEARNING.md`: Implementation plan for Phase 3 improvements
- `TRAINING_IMPROVEMENTS_TEMPLATE.md`: Template for training experiments
- `.env.template`: Environment variable template for W&B configuration
- Updated `CLAUDE.md`: Comprehensive project documentation refresh

#### Modified Files

- **`.gitignore`**: Added W&B directories, training artifacts, profiling files
- **`alpha_zero/utils/__init__.py`**: Exported all new Phase 3 modules
  - CurriculumStage, CurriculumManager, AdaptiveDifficultyController
  - EnhancedRewardShaper, WinConditionEvaluator
  - TunedEnvironmentWrapper, EarlyTerminationConfig, ProductionConfig
  - ParameterSchedule, ResourceManager
  - WandbLogger, WandbConfig, WANDB_AVAILABLE flag
- **`requirements.txt`**: Added new dependencies
  - `wandb>=0.15.0`: Experiment tracking
  - `gymnasium>=0.29.0`: Environment compatibility
  - `tqdm>=4.65.0`: Progress bars
  - Additional testing dependencies

### Technical Highlights

#### Design Patterns

- **Dataclass Configuration**: All configuration uses typed dataclasses for IDE support
- **Factory Pattern**: ParameterSchedule.create() for schedule instantiation
- **Wrapper Pattern**: TunedEnvironmentWrapper for non-invasive environment modification
- **Strategy Pattern**: Multiple schedule types implementing common interface
- **Optional Dependencies**: W&B integration with graceful fallback when unavailable

#### Performance Considerations

- Potential-based reward shaping preserves optimal policy (mathematically proven)
- Curriculum learning reduces sample complexity through staged difficulty
- Early termination prevents wasted computation on decided games
- Batch-aware resource management for memory efficiency

#### Testing Philosophy

- 400+ test methods across 33 test files
- Unit tests validate individual components in isolation
- Integration tests verify component interactions
- Mock-based W&B tests avoid API calls during CI
- Parametrized tests cover edge cases and boundary conditions

## [Previous Releases]

For changes prior to the Phase 3 Enhanced Training Pipeline, please refer to the git history.

---

*This changelog documents the feature/improve-learning-pipeline branch changes.*

[Unreleased]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v1.8.0...v2.0.0
[1.8.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v1.3.0...v1.3.0
[1.2.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v0.14.1...v1.2.0
[0.14.1]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v0.13.0...v0.14.1
[0.13.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v0.10.2...v0.11.0
[0.10.2]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v0.10.0...v0.10.2
[0.10.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/Mango-Metrics-NLM/Civ6-AlphaZero/releases/tag/v0.8.0
