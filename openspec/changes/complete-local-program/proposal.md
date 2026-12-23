# Complete the program on one local machine

## Why

The code for a first validated learning run is built and CI on `dev` is green, but the
claim the project exists to test has never been tested: A1 and A1-R have not run, and no
trained policy has played a live game. The remaining work is spread over two program plans,
two gap registers and three open changes. None of them says what "complete" means on one
workstation, or what that workstation must satisfy first.

A check on 2026-12-22 of `dev` (`b9815abd`) on the maintainer's Windows machine found
conditions that CI, which runs Linux on CPU, cannot see:

- torch sees no CUDA device, so the GPU-first A1 cards cannot start;
- the everyday virtual environments do not match the pinned tool and library versions;
- the governance suite does not finish. The prohibited-action guard runs a `python3` that
  never returns (a Windows Store alias), so one guard call takes about 60 s against a 10 s
  hook limit. With a working `python3` the same call takes 3 to 5 s and denies correctly;
- the distributed dry run completes, but in 4.6 minutes, too slow for a smoke test.

## What Changes

- A new capability, `local-operation`, states what the machine must satisfy before a
  registered run, what each completion level means, and which evidence closes it.
- `kb/specs/20261222-local-completion-plan.md` orders the existing `LF-*` and `GM-*` items
  into gated sprints. It adds no competing register and changes no registered protocol.
- The guard gets a bounded interpreter probe, and the distributed dry run gets a bounded
  profile. Both are tasks here, not edits in this proposal.

## Impact

- This proposal changes documents only. No file on the release play path is touched, so no
  evidence becomes stale.
- Affected specs: `local-operation` (new).
- CONFIRM-FIRST later: the distributed dry-run profile, network architecture for the live
  interface, and any game-rule change. Each needs its own approval.
- Maintainer-only: merges, tags, credentials, drivers and system settings.
