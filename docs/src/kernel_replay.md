# Kernel capture and replay

When an application misbehaves on ZLUDA, the hard part is finding which kernel computes the wrong thing. Kernel capture records kernel launches on a GPU where the application works (an NVIDIA GPU) together with all the memory the kernels can see. `zluda_replay` then runs every recorded launch on another GPU and compares the memory afterwards. A launch that does not match is a small, repeatable test case that needs neither the application nor the NVIDIA GPU anymore.

## Check the setup

`zluda_replay selftest` runs a small built-in kernel and checks its result. Run it once on each machine before anything else.

* NVIDIA GPU: `zluda_replay.exe selftest`
* ZLUDA: `zluda.exe -- zluda_replay.exe selftest`

For 32 bit applications such as PhysX games use the `zluda.exe` and `zluda_replay.exe` from the `32` directory on both machines.

## Record

Recording is part of [zluda_trace](troubleshooting.md). Set the environment variable `ZLUDA_CAPTURE=1` and collect a trace as usual, for example on an NVIDIA GPU:

```
set ZLUDA_CAPTURE=1
zluda.exe --nvidia-trace -- <APPLICATION> <APPLICATION_ARGUMENTS>
```

The capture is written to a `capture` directory inside the trace directory. Recording a launch reads all live GPU memory twice, so the application will stutter while launches are being captured.

| Variable | Default | Meaning |
|---|---|---|
| `ZLUDA_CAPTURE` | off | `1` records into `<trace directory>\capture` |
| `ZLUDA_CAPTURE_DIR` | | Record into this directory instead, works without a trace directory |
| `ZLUDA_CAPTURE_PER_KERNEL` | `2` | How many launches of each kernel to record |
| `ZLUDA_CAPTURE_SKIP` | `0` | How many launches of each kernel to let pass first, to get past startup |
| `ZLUDA_CAPTURE_EVERY` | `1` | After the skipped ones, record only every n-th launch of each kernel |
| `ZLUDA_CAPTURE_KERNELS` | all | Comma separated list, record only kernels whose name contains one of the entries |
| `ZLUDA_CAPTURE_MAX_MB` | `4096` | Stop recording new launches once the capture holds this many MiB, `0` for no limit. The launch being recorded when the limit is reached still finishes, so the capture can end up larger by up to two copies of the GPU memory |
| `ZLUDA_CAPTURE_REGIONS` | `all` | `args` records only allocations that kernel arguments or textures point into. Much faster, but wrong for kernels that follow pointers stored in GPU memory |

## Replay

Copy the capture directory to the machine with the GPU under test.

```
zluda_replay.exe list <CAPTURE_DIR>
zluda.exe -- zluda_replay.exe run <CAPTURE_DIR>
```

Every launch is reported as:

* `exact`: all memory is identical
* `within tolerance`: only floating point differences below the tolerance (`--rtol`, `--atol`, or `--exact` to allow none)
* `MISMATCH`: with the first few differing words of every region
* `ERROR`: the launch could not be replayed

The exit code is 0 if everything matched, 1 on a mismatch and 2 on an error. `--json <FILE>` writes the full report, `--kernel <TEXT>` and `--launch <SEQ>` select launches.

Replay a capture on the GPU it was recorded on first. Kernels that are not deterministic (data races, atomics) will show differences there too, and those differences are not ZLUDA bugs.

## Limitations

* Launches that pass their parameters as `kernelParams` are recorded only if the parameter layout can be read from the module's PTX. Others are skipped and noted in `errors.log` inside the capture. Replay passes all parameters as one packed buffer (the `extra` argument of `cuLaunchKernel`), or as `kernelParams` with `--kernel-params`.
* Modules must be PTX text. Precompiled modules are not recorded.
* The recorder does not know data types. Memory is compared as 32 bit words: words that look like integers must be identical, everything else is compared as `float`.
* Allocations end up at different addresses during replay. Pointers in the kernel arguments are found heuristically (any pointer-sized word that falls inside an allocation) and listed as `arg_pointers` in the launch's JSON file, which can be edited by hand. Pointers stored inside GPU memory are only rewritten with `--relocate-embedded`.
* `--relocate-embedded` can mistake small floats for pointers and corrupt them, which shows up as mismatches even on the GPU the capture was recorded on. `--relocate-align <N>` only rewrites values that are a multiple of N. A larger N corrupts fewer floats but can miss real pointers, so compare against a replay with the same options on the recording GPU.
* Module globals are restored only if the application asked for their address. Surfaces and arrays are not recorded.
* A capture can only be replayed by a `zluda_replay` of the same bitness as the recorded application.

## Testing without a GPU

`kernel_replay_mock` is a fake CUDA driver that computes the self test kernel on the CPU. It is used by the end-to-end test:

```
cargo build -p zluda_trace -p kernel_replay_mock
cargo test -p kernel_replay -p zluda_replay
```
