# Design

## D1. Restore the GPUs rather than re-register on CPU
The registration, both cards and T0b name two CUDA devices. Restoring them keeps the
registration untouched. CPU stays the written fallback: T0b timed CPU at 18.99 s per game
against 23.96 s (`cuda:0`) and 22.73 s (`cuda:1`), so nothing is lost on search speed.
Falling back needs a re-registration before any A1 game and a reproduction check on CPU.
Decide once. If the GPUs are not back after one repair attempt, take the fallback.

## D2. Keep code, environments and data outside the sync folder
A sync client can lock or rewrite files during a run, and an interrupted registered run is
VOID. The working clone, environments and data root move to a local data disk. GitHub is
the backup for code; evidence bundles are committed.

## D3. Fix what is off the play path now, and defer the rest
The guard, tests and docs are off the release play path. Any change to a file listed in
`scripts/release_play_path.txt` lands before the release candidate or waits until v2.1.0
ships. The task checks the file against that list before editing it.

## D4. One registered run at a time
Work in progress is one registered run, with nothing else heavy on the machine. Bridge
features stay frozen until A1 has run, as decided on 2026-11-23.

## D5. The live game needs a decision, not more search
Trained MicroCiv networks take 13 channels and 376 actions. The live path uses 84 channels.
The expressivity census returned "stop": the simulator can express 26.67% of the offered
commands, under the 30% line. Two routes exist:

- **R-A, grow the simulator** along the `GM-S*` rungs until the census passes.
- **R-B, decouple the network** from its board, so one policy scores the commands the live
  game offers, trained in the simulator only (NG-1 stands).

Recommendation: a time-boxed R-B spike with random and scripted baselines, while R-A
proceeds one rung at a time. Both are CONFIRM-FIRST, and each gets its own change.

## D6. Statistics
- Registered verdicts use the registered rule. No interim look changes a run.
- A1 can detect about +50 Elo. A smaller real gain will probably read as inconclusive.
- Live games are few and slow, so live results are descriptive until a powered protocol is
  registered.
