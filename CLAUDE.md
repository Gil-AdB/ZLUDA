# Session context (fork-local notes, drop this file before any upstream PR)

Carried over from an earlier Claude Code cloud session so a new session can pick
up where it left off.

## Goal

Good GPU PhysX for old 32-bit games (Mirror's Edge, Batman Arkham series,
Mafia II, Borderlands 2, Metro 2033) on an AMD RX 9070 XT through ZLUDA.
NVIDIA and Intel support are a bonus. Witcher 3 is out of scope: it only uses
CPU PhysX.

## Machines

* Two Windows machines on the local network, reachable from each other over
  SSH, both with WSL: GODZILLA and monster. One has the RX 9070 XT, the other
  an RTX 2060 (ask the user which is which).
* The 2060 runs 32-bit CUDA natively and is the ground truth: record captures
  there, replay them on the 9070 XT.
* Builds and GPU runs must happen on the Windows side, not inside WSL. WSL is
  fine for driving them through `cmd.exe` or PowerShell.
* Keep the game version and the PhysX System Software identical on both
  machines so the same kernels load.

## State of upstream ZLUDA (checked against master eb89ae3, 2026-11-11)

* 32-bit CUDA for PhysX merged in #651 (2026-07-08): `zluda32` (32-bit
  nvcuda/nvapi) forwards calls over shared memory to `zluda64_server`.
  Performance work in #669, 64-bit GameWorks PhysX in #693.
* Docs: `docs/src/physx32.md`. Tested games: Mirror's Edge, Alice: Madness
  Returns, Mafia II Classic. Needs the current NVIDIA PhysX System Software,
  not the legacy one.
* Open gaps:
  * `cu_ctx_destroy_v2` in `zluda32/src/lib.rs` only drops local state, so
    reinitializing PhysX (changing settings, restarting a scene) can crash,
    hang or fall back to CPU. Tracked in issue #656.
  * Batman: Arkham Origins on High PhysX: geometry explosions.
  * Issue #660: several AMD users still get CPU PhysX after following the docs.
    Undiagnosed.
  * Device selection hard-coded (`cuDeviceGetCount` returns 1).
  * Texture reference setters for address mode, filter mode, mipmap and
    anisotropy are empty stubs in `zluda32/src/lib.rs`, a possible source of
    visual glitches (not confirmed).
  * Several dark API hooks and unknown opcodes return NOT_SUPPORTED.

## The `kernel-replay` branch (this branch)

Differential testing harness, one commit on top of upstream master:

* `kernel_replay/`: capture format, recorder, replayer, memory diff. No CUDA
  dependency.
* `zluda_trace/src/capture.rs` plus hooks in `zluda_trace/src/lib.rs`:
  `ZLUDA_CAPTURE=1` records kernel launches with GPU memory before and after.
* `zluda_replay/`: CLI with `list`, `run`, `selftest`. Builds for 32-bit
  Windows without the rest of ZLUDA.
* `kernel_replay_mock/`: fake CUDA driver on the CPU, for tests only.
* User docs: `docs/src/kernel_replay.md`.

Verified only on Linux: 16 tests pass, including an end-to-end
record-through-zluda_trace-then-replay run on the fake driver. Never run on
Windows or a real GPU. The `zluda_trace` changes have not been compiled for
Windows. The self-test PTX passes ZLUDA's parser but has never executed on a
real driver.

Known limits: only launches with a packed parameter buffer (`extra`, what
PhysX uses) are recorded; argument pointers are found heuristically; pointers
stored in GPU memory are rewritten only with `--relocate-embedded`; recording
reads all live GPU memory twice per captured launch.

## Next steps

1. Build the branch for 64-bit and 32-bit Windows (`docs/src/building.md`).
   Fix Windows-only compile errors in `zluda_trace`/`zluda_replay`.
2. `zluda_replay selftest` natively on the 2060, then through the 32-bit
   `zluda.exe` on the 9070 XT.
3. Run FluidMark (or the PhysX 2.8.1 SDK samples) through ZLUDA on the 9070 XT.
   If it falls back to CPU, that reproduces #660; fix that first.
4. Record FluidMark on the 2060 with `ZLUDA_CAPTURE=1` and `--nvidia-trace`,
   copy the capture over, `zluda_replay run` it on the 9070 XT, fix mismatching
   kernels, repeat per game.
5. Upstream small, test-backed fixes to vosen/ZLUDA; the maintainer works on it
   in spare time.

## Working rules

* Push only to this fork (`Gil-AdB/ZLUDA`). Don't open PRs upstream without the
  user asking.
* Report results faithfully: say what ran on real hardware and what didn't.
