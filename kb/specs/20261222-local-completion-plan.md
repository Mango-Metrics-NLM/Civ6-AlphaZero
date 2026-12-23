# Local Completion: Program Plan

**Date:** 2026-12-22 · **Change:** `openspec/changes/complete-local-program`
**Status:** proposed, awaiting maintainer approval
**Builds on:** [`20261111-local-first-and-branching-plan.md`](20261111-local-first-and-branching-plan.md),
[`20261119-game-mechanics-plan.md`](20261119-game-mechanics-plan.md) and their gap registers. Those stay the
registers; this plan orders them for one workstation.

## 1. What complete means

| Level | Finished when | Evidence | Outlook |
|---|---|---|---|
| C0 Healthy machine | Readiness check and `make verify` pass locally | Recorded counts | Expected |
| C1 Learning verdict | A1 is run and published, plus A1-R or A1-P as the rule says; v2.1.0 ships | Evidence bundle | Expected; the verdict itself is unknown |
| C2 Working loop | An unattended local loop trains, gates and can promote (v2.2) | Loop run and draw rate | Likely, once draws are controlled |
| C3 Trained live play | A trained checkpoint plays 50 live turns against a scripted comparison | Live transcript | Uncertain; needs a new policy interface |
| C4 Mastery | Beats the built-in AI in full games | Powered protocol | Research; not promised on this hardware |

"Complete" for this plan is C0 to C3. C4 stays the charter's direction. A FAIL at C1 still
completes C1: the project then knows the answer.

## 2. Measured baseline, 2026-12-22, `dev` at `b9815abd`

Run on Windows with unpinned library versions, on CPU, two torch threads.

| Check | Result |
|---|---|
| Unit, not slow | 13,127 passed, 1 failed |
| Integration | 606 passed, 6 failed |
| Regression | 482 passed, 1 failed |
| Governance | Did not finish: the guard's `python3` never returned |
| Validators, A1 registration digest, both A1 prices | Pass; 980 games each |
| Training, orchestrator and bridge dry runs | Pass in 15 s, 16 s and 8 s |
| Distributed dry run | Passes in 4.6 minutes |
| CUDA devices visible | 0; two are registered |

Five of the eight failures come from an MLflow version outside the project's pin. The other
three passed when rerun on a quieter machine; load is the likely cause, not a proven one.
Lint, types, coverage, cloud, security and end-to-end suites were not run locally. CI on
`dev` is green for its required checks.

### Live run reported the same day

Another session played `dev` at `b9815abd` in the real game over the socket, with random weights. These are
its reported results; no evidence bundle is committed.

- 72 commands sent and answered: 56 accepted, 16 refused, all `END_TURN_BLOCKED`. Turns 1 to 11 ended.
- The first run crashed on a state timeout. The cause is confirmed in the code: `agent_loop.py` catches the
  file transport's `StateTimeoutError`, and the socket path raises a different class of the same name.
- Two modal pop-ups froze the turn until closed by hand, so the run was not unattended.
- The mod stops listening about 30 s after a turn starts; an agent started later waits for the next turn.

These come before the pantheon blocker in Sprint 4.

## 3. Sprints and gates

Sprints end at a gate, not on a date.

| Sprint | Goal | Entry | Exit gate |
|---|---|---|---|
| 0 | Workstation ready | Plan approved | Both cards, pinned locally, pass `--probe` on the registered devices, or CPU is re-registered; the operator checks are recorded |
| 1 | Green local baseline | Sprint 0 | `make verify` passes on pinned versions |
| 2 | Learning verdict, v2.1.0 | Sprint 1 | Evidence verifier passes; release tagged |
| 3 | Loop that can promote, v2.2 | v2.1.0 | Draw rule met; one loop run committed |
| 4 | Live blockers | A1 has run | Scripted policy plays 100 turns |
| 5 | Trained live play | Sprints 3 and 4 | 50 live turns with a trained checkpoint; v3.0 decision |

Task lists with checkboxes live in the change's `tasks.md`.

**Pinning the cards.** Both A1 cards are committed with an all-zero `sha`, which `run_card` refuses even
for `--probe`. For the Sprint 0 probe, set `sha` locally to a merged `dev` commit that carries the
registration in force, then put the placeholder back. After the release candidate is tagged (task 3.1),
set it to that commit and probe again. Neither edit is committed.

### Branches after A1

| A1 | A1-R | Next |
|---|---|---|
| PASS | PASS | Learning may be claimed; go to Sprint 3 |
| PASS | FAIL or inconclusive | No claim; publish both; diagnose before any new registration |
| FAIL | not run | Publish; follow the order below |
| Inconclusive | not run | Publish; follow the order below; only then consider a larger registered run |
| VOID | n/a | Follow "After a VOID" in `docs/EVALUATION.md` section 7.1 |

Section 7.1 fixes the order of the follow-up experiments:

1. **Check the target-sharpness trigger (T1, T2)** once A1 finishes, whatever its verdict.
   `scripts/check_learning_trend.py` reports it.
2. **If either fires, the Option E ablation is the next new experiment.** Run B (sigma in halving) goes
   first; run C only if the maintainer has chosen its normalisation.
3. **If neither fires,** a FAIL or inconclusive A1 is diagnosed through A1-P (PUCT, same seed) first.
   After a FAIL, A1-P runs in either case; if the trigger fired, it follows Option E.
4. **Then** diagnose by layer (targets, value, policy, search), and only then consider a larger run.

Option E, A1-P and any larger run are each registered on their own before they start, at 1,000 games or
fewer. A1-R is already registered, so after a PASS this plan runs it before Option E; section 7.1 does
not order those two. None of these follow-ups holds up v2.1.0, which can ship with the claim withheld.

## 4. What each role asked for

| Role | Position taken | Effect on the plan |
|---|---|---|
| Product owner | Value is a trustworthy answer, then a visible live demo | Levels C1 and C3; FAIL still counts as delivery |
| Scrum lead | The maintainer's time is the constraint | One registered run at a time; at most three open pull requests |
| SDLC lead | CI on Linux hid three Windows problems | Local `make verify` before the tag |
| ML scientist | One seed proves little; A1 detects about +50 Elo | A1-R before any claim; no interim looks |
| AI engineer | Trained networks do not fit the live interface | Design D5: spike before building |
| Civ 6 expert | The game stops on choices the bridge cannot make, before tactics matter | Blockers before policy work; fixed saved start |

One author wrote these as viewpoints; they are not independent reviews.

**Live protocol proposed by the Civ 6 view:** one ruleset for the whole program, a small map,
one fixed saved start, Prince difficulty, and every blocker logged by name. Pantheon stopped
the last run at turn 41. Policy slots, governors, envoys, great people, era dedications and
world congress are the likely next ones; that list is domain knowledge, not measured here.

## 5. Working agreement

- **Ready:** the task names its requirement, its test, its game budget and its owner.
- **Done:** failing test first, negative control recorded, `make verify` passes, docs and
  ledger updated, reviewed in a separate context, merged by the maintainer.
- **Budget:** at most 1,000 games a job. A1 and A1-R are priced at 980 each. T0b put A1 near
  6.1 hours of games, training time not included.

## 6. Traceability

| Requirement (`local-operation`) | Tasks | Acceptance check |
|---|---|---|
| Workstation is ready | 1.1 to 1.8, 3.2 | `run_card --probe` on both cards, plus the recorded operator checks (sync roots, restarts, sleep) |
| Local baseline is green | 1.4, 2.5 | `make verify` |
| Guard answers within its limit | 2.1, 2.2 | New governance test with a hanging `python3` |
| Smoke tests are bounded | 2.3, 2.4 | Timed distributed dry run |
| Completion by level and evidence | 3.3 to 3.7, 4.3 | `scripts/verify_release_evidence.py` |
| Live play only for a trained policy | 5.2 to 6.3 | Committed live transcript |

## 7. Risks

| Risk | Response |
|---|---|
| GPUs do not come back | CPU fallback, registered before the first A1 game |
| A restart voids a run | Pause updates and sleep; run A1 and A1-R separately |
| A1 is inconclusive | Accept it; do not extend the run |
| A fix makes evidence stale | Check `scripts/release_play_path.txt` before each edit |
| Draws block promotion | LF-B2 rule before the loop is automated |
| Live interface work grows without end | Time-boxed spike, then go or no-go |

## 8. Decisions for the maintainer

1. Approve C0 to C3 as "complete". Recommended.
2. Restore the GPUs, with CPU as the fallback after one attempt. Recommended.
3. Approve the R-B spike only after the A1 verdict. Recommended.
