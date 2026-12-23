# Tasks

Order, gates and owners: `kb/specs/20261222-local-completion-plan.md`. "Maintainer" marks a
step only the maintainer can do.

## 1. Sprint 0: workstation
- [ ] 1.1 Maintainer: confirm the open finding in `docs/runbooks/secret-scanning.md` is revoked at the provider, and record the date
- [ ] 1.2 Maintainer: restore both registered GPUs, or choose the CPU fallback (design D1)
- [ ] 1.3 Save uncommitted and unpushed work, then make a fresh clone of `dev` outside the sync folder
- [ ] 1.4 Build the pinned development environment there; record `pip freeze`
- [ ] 1.5 Unset cloud variables in the run shell; confirm no search override is set
- [ ] 1.6 Maintainer: pause automatic restarts and sleep for the run window
- [ ] 1.7 Record the operator checks the probe does not make: every sync client on the machine and the folders it manages, with the data root outside all of them; restarts paused until after the run window; sleep off
- [ ] 1.8 Pin both A1 cards locally to a merged `dev` commit that carries the registration in force, run `--probe` on each, then restore the placeholder; do not commit the edit

## 2. Sprint 1: green local baseline
- [ ] 2.1 Failing test first: the guard with a `python3` that never returns
- [ ] 2.2 Bound the guard's interpreter probe; negative control recorded
- [ ] 2.3 Failing test first: the distributed dry run finishes in 60 s
- [ ] 2.4 CONFIRM-FIRST: bound the distributed dry run's simulations, board and turns
- [ ] 2.5 Run `make verify` on the pinned environment; record every count
- [ ] 2.6 Triage open pull requests: merge, refresh or close each

## 3. Sprint 2: first learning verdict (v2.1.0)
- [ ] 3.1 Maintainer: merge the `dev` to `qa` promotion and tag the release candidate
- [ ] 3.2 Pin both cards locally to the release candidate's commit (not committed); probe both; repeat and record the 1.7 checks
- [ ] 3.3 Run A1 (980 games), uninterrupted; commit the evidence whatever the verdict
- [ ] 3.4 Whatever the verdict, check the T1/T2 trigger with `scripts/check_learning_trend.py` and record it
- [ ] 3.5 Run A1-R (980 games) if A1 passes
- [ ] 3.6 Build and verify the release bundle
- [ ] 3.7 Maintainer: release v2.1.0
- [ ] 3.8 If T1 or T2 fired: register the Option E ablation on its own (run B first), then run it. Does not hold up 3.7
- [ ] 3.9 If A1 failed, or was inconclusive with no trigger: register A1-P on its own, then run it (after 3.8 if that applies). Consider a larger run only after this

## 4. Sprint 3: a loop that can promote (v2.2)
- [ ] 4.1 Horizon decision by LF-B2 (60 turns, then 100, else LF-B4)
- [ ] 4.2 Promotion policy decision, with its feasibility report
- [ ] 4.3 One unattended local loop: self-play, train, gate, resume; at most 1,000 games a job

## 5. Sprint 4: live bridge blockers
- [ ] 5.1 Lift the bridge freeze once A1 has run
- [ ] 5.1a Failing test first: a state timeout raised by the socket transport is retried by the agent loop (it catches `file_bridge.StateTimeoutError`; `log_tailer` raises its own class)
- [ ] 5.1b Modal pop-ups (natural wonder, advisor tip): detect and close them, or report them as a named blocker
- [ ] 5.1c An agent that starts after the mod's 30 s command window is heard in the same turn, or is told why not
- [ ] 5.2 Answer the pantheon blocker; list every other blocker met
- [ ] 5.3 Finish `fix-bridge-fail-closed` 3.2 (live hostile combat)
- [ ] 5.4 Scripted policy: 100 live turns with no unsupported blocker

## 6. Sprint 5: a trained policy in the live game
- [ ] 6.1 CONFIRM-FIRST: approve the R-B spike as its own change (design D5)
- [ ] 6.2 Next `GM-S*` rung, one at a time, each with its own change
- [ ] 6.3 Trained checkpoint plays 50 live turns, compared with the scripted policy
- [ ] 6.4 Go or no-go review for v3.0
