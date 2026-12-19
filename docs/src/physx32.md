# PhysX and GameWorks

## Prerequisites

Install the latest [NVIDIA PhysX System Software](https://www.nvidia.com/en-us/drivers/physx/physx-9-26-0703-driver/). Most PhysX-enabled games ship with their own outdated versions of PhysX, which are not recommended for use with ZLUDA.

## Setup


* <i class="fa-brands fa-steam"></i> Steam game

  Open the game's "Properties" and enter the following in "Launch Options":

  `"<PATH_TO_ZLUDA>\zluda-gui.exe" -- %command%`

  ![](steam.png)

* Using the launcher directly

  Open a command prompt and launch the game with the launcher `zluda-gui.exe`:

  `<PATH_TO_ZLUDA>\zluda-gui.exe -- <PATH_TO_GAME_EXE>`

* System-wide install

  <i class="fa-solid fa-triangle-exclamation"></i>
  This is not a recommended way to load ZLUDA. Use it only if nothing else works.
  <i class="fa-solid fa-triangle-exclamation"></i>

  * Copy `nvapi.dll` and `nvcuda.dll` from the `32` directory to `C:\Windows\SysWOW64` (requires Administrator permissions)
  * Set the `ZLUDA64_PATH` environment variable to the ZLUDA directory (it must contain `zluda64_server.exe`)

## Outdated PhysX in games

Many games ship PhysX files that only contain GPU code for NVIDIA GPUs from before 2013. ZLUDA can't run that code.
NVIDIA PhysX System Software contains newer builds of those files for some of the games. If you start a game with the ZLUDA launcher, ZLUDA checks the game's own files and, if they are outdated, loads the newer ones from NVIDIA PhysX System Software. ZLUDA does not contain any PhysX files and does not modify the game. If there is no newer build for a game, the game's own files are used.

This does not happen if you use the system-wide install.

To always use the files that came with the game, set the `ZLUDA_KEEP_BUNDLED_PHYSX` environment variable to `1`.

## Troubleshooting

Start by running ZLUDA with a simple PhysX application. Two good choices are:

* [Fluidmark](https://www.geeks3d.com/20130308/fluidmark-1-5-1-physx-benchmark-fluid-sph-simulation-opengl-download/)
* Samples from the [PhysX SDK](https://developer.download.nvidia.com/PhysX/2.8.1/PhysX_2.8.1_SDK_Core.msi) (once installed, available in the `Bin\win32` directory of the SDK)

If your game does not work, try collecting a trace.

* When using the launcher (through Steam or directly)

  Add the `--zluda-trace` option to `zluda-gui.exe`.
  If you have access to an NVIDIA GPU, you can also collect a trace on NVIDIA with `--nvidia-trace`.

  ![](steam_trace.png)

* When using a system-wide install

  <i class="fa-solid fa-triangle-exclamation"></i>
  This is not a recommended way to load ZLUDA. Use it only if nothing else works.
  <i class="fa-solid fa-triangle-exclamation"></i>

  * Copy `nvapi.dll` and `nvcuda.dll` from `32\trace` to `C:\Windows\SysWOW64`
  * Set the `ZLUDA_NVAPI32_LIB` environment variable to the full path of `32\nvapi.dll`
  * Set the `ZLUDA_CUDA32_LIB` environment variable to the full path of `32\nvcuda.dll`

Read more about traces [here](troubleshooting.md).

### Physics that explodes or glitches

Cloth or debris that flies apart, or objects pulled to the middle of the map,
can come from GPU work running in the wrong order. By default
`zluda64_server` waits for the GPU before freeing memory, binds textures
itself (HIP's texture binding waits for all queued work, and without that
wait its binding made Batman: Arkham Origins explode), and does downloads
with a small kernel queued behind the game's work. To test other waits, set
`ZLUDA_32BIT_SYNC` before starting the game, to a comma separated list of:

* `all`: wait before every call. Slowest, use it to check whether a problem
  is an ordering problem at all
* `launch`, `event`, `alloc`, `texref`: wait before kernel launches, event and
  stream calls, allocations, or texture reference changes
* `upload`, `download`, `devcopy`, `memset`: wait before uploads, downloads,
  device to device copies or memsets. `copy` selects all four
* `nocopy`, `notexref`: turn those waits off
* `htod`: wait for every asynchronous upload to finish

`ZLUDA_32BIT_FAST` changes how the server hands work to the GPU, a comma
separated list of:

* `nodownload`: download with the driver's copy, after waiting for the GPU.
  Slower
* `notexref`: bind textures through HIP, which waits for the GPU each time.
  Much slower in PhysX, which rebinds about 3000 times a second
* `none`: both of the above
* `flush` or `flush=N`: give queued work to the GPU every N launches
  (default 16) instead of only when something waits. HIP on Windows keeps
  launches back until then

Batman: Arkham Origins on PhysX High, RX 9070 XT, benchmark: 55 fps average and
41 minimum with `none`; 60 average (the frame cap) and 58 minimum with the
defaults.

`ZLUDA_32BIT_STATS=<file>` makes `zluda64_server` write how often it waited
and for how long, and the number of calls of each function, to `<file>` every
5 seconds, and the totals over time to `<file>.csv`. With
`ZLUDA_32BIT_PROFILE=1` as well, it also times every kernel launch on the GPU
and lists the kernels by total GPU time. Each timed launch costs about 30
microseconds on AMD, which also shows up in the times of short kernels, so use
it only to compare long kernels, and `zluda_replay run --time` for exact
kernel times.

Functions the game calls that ZLUDA doesn't support are listed in
`%TEMP%\zluda32_unsupported.log`.

## Supported games

ZLUDA has been tested with:
* Mirror's Edge
* Alice: Madness Returns
* Mafia II (Classic)

Games with known issues:
* Batman: Arkham Origins with PhysX set to Normal can lead to geometry
  explosions (High works)

Most games should work. If your game does not work, see the [Troubleshooting](#troubleshooting) section above. If that does not help, contact us on Discord or GitHub.