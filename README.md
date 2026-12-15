# Unified Particle Simulation

**Advanced Computer Graphics 2026** · Topic 3, Physical Simulation · Individual project

A canvas hammock sags under the weight of water. Pull the fabric and the water shifts. Cut a hole and it drains. The same particle solver also models a tearing balloon, a dam break and objects floating at different depths.

[Scenes](#scenes) · [Run the interactive demo](#run-the-interactive-demo) · [Reproduce the film](#reproduce-the-film) · [Validation](#validation) · [Benchmarks](#benchmarks)

## Scenes

The full film runs for **95.8 seconds**. Its split screens compare simulated particles with the corresponding Blender Cycles frames. The seven silent H.264 videos use 1920 × 1080 at 30 fps.

| Scene | What to look for | Video |
| --- | --- | --- |
| [Water balloon](scenes/balloon.py) | The stretched membrane tears and recoils. The water briefly holds its shape, falls into the tub and produces a rebound jet. | `balloon.mp4` (30.0 s), `balloon_particles.mp4` (11.6 s) |
| [Backyard](scenes/backyard.py) | A watering can pours about 17 litres onto a hammock. Three ducks float until one corner comes loose and the water spills onto the deck. | `backyard.mp4` (12.7 s) |
| [Dam break](scenes/dam_obstacles.py) | A wave splits around a fixed pillar, topples wooden blocks and lifts two ducks. The replay shows 1.35 seconds of motion at quarter speed. | `dam_obstacles.mp4` (5.0 s), `dam_replay.mp4` (5.4 s) |
| [Buoyancy](scenes/buoyancy.py) | Eight objects with densities from 120 to 7,800 kg/m³ enter a tank. A side view shows the waterline. | `buoyancy.mp4` (7.6 s) |

The compilation, `film.mp4`, omits the last five seconds of the balloon clip. The standalone clip keeps the full ending. The original videos live outside Git. If you have the seven originals in `renders/final/`, verify them from the repository root with `(cd renders/final && shasum -a 256 -c ../../experiments/final.sha256)`.

## Run the interactive demo

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) on macOS or Linux. Run these commands from the repository root. The first command installs the locked dependencies. The next two prepare the assets.

```bash
uv sync --frozen --python 3.12
.venv/bin/python scripts/fetch_assets.py
.venv/bin/python scripts/make_dart.py
.venv/bin/python scripts/fetch_assets.py --check
```

Start the backyard with the automatic corner release disabled. Give Taichi time to compile its kernels on the first launch.

```bash
.venv/bin/python scripts/live.py scenes/backyard.py --set radius=0.006 release=false
```

Wait until the ducks land. Drag the fabric, point at the bottom of the hammock and press **P** to cut a hole. Press **U** to release all pins or **R** to reset. Omit `release=false` to replay the scripted corner release at 6.6 seconds.

| Input | Action |
| --- | --- |
| Left drag | Pull cloth, a rigid body or a handful of water |
| Right drag, W / S | Orbit, zoom in or out |
| P / U | Cut the cloth under the cursor, release all pins |
| F / O | Throw a rigid body, toggle an emitter where available |
| Space / R / Esc | Pause or resume, reset, quit |

The [live viewer](scripts/live.py) uses the same solver at a coarser resolution. [Taichi GGUI](viewer/view.py) draws water particles and solid meshes directly. There is no Blender dependency for the live window.

For a quick headless check without downloaded assets, run `.venv/bin/python scripts/sim.py scenes/dam_break.py --frames 10 --arch cpu` after installing dependencies.

## How the solver works

[Each substep](acgsim/world.py) predicts positions, builds a neighbourhood grid, iterates material and contact constraints, then updates velocities. Scene scripts schedule inputs such as object releases and pouring. The solver determines the response.

| Component | Implementation |
| --- | --- |
| [Neighbour search](acgsim/core/grid.py) | Spatial hashing and GPU counting sort with a [blocked prefix scan](acgsim/core/scan.py). Distance checks filter candidates from 27 neighbouring cells. |
| [Water](acgsim/physics/fluid.py) | Position Based Fluids with XSPH velocity smoothing and vorticity confinement. Rigid samples contribute to density and receive reaction corrections. |
| [Cloth](acgsim/physics/cloth.py) | XPBD stretch and bending constraints, graph colouring and strain-based tearing near crack tips. |
| [Thin-shell contact](acgsim/physics/thin_shell.py) | A contact corrects the particle and the three vertices of the nearest candidate triangle. The side at the start of the substep helps prevent tunnelling. Torn triangles stop blocking water. |
| [Rigid bodies](acgsim/physics/rigid.py) | Shape matching of mass-weighted particle clusters, [mesh sampling](acgsim/geometry/shapes.py) and [frictional contact](acgsim/physics/contact.py). |
| [Rendering](render/blender/render.py) | [Anisotropic surface reconstruction](render/reconstruct.py), marching cubes, [wet maps](render/wetmaps.py) and Cycles shading. The optional whitewater pass is off in the final film. |

## Reproduce the film

[The script](experiments/reproduce_final.sh) combines the final settings from [rounds 7, 9 and 10](experiments/archive/README.md). Preview every command without starting a simulation or renderer.

```bash
bash experiments/reproduce_final.sh --dry-run
```

| Scene | Particle radius | Simulation rate | Simulation frames | Frames saved |
| --- | ---: | ---: | ---: | --- |
| Backyard | 1 mm | 60 Hz | 600 | All |
| Buoyancy | 2.5 mm | 60 Hz | 480 | All, including frame 479 for validation |
| Balloon | 1 mm | 480 Hz | 1,800 | Selected shots |
| Dam break with obstacles | 2 mm | 240 Hz | 720 | Main shots and replay |

For a full rebuild use a Linux CUDA machine, ample scratch storage and Blender 4.2 LTS. Set `BLENDER` to the executable. Each simulation uses double precision on one GPU. `GPUS` controls the number of parallel render workers and defaults to one. The production settings use 256 samples for the shaded views and 128 for particle views.

```bash
export BLENDER=/path/to/blender
GPUS=1 bash experiments/reproduce_final.sh --run
```

The script keeps simulation data, frames and edit metadata under `out/final-demo/`, then copies the seven MP4s into `renders/reproduced/`. It stops if either directory already exists. Move prior output aside before starting a new run. It never writes to `renders/final/`. Fresh simulations and encodes can vary across systems. The [checksums](experiments/final.sha256) identify the original files only.

## Validation

Check the shot lists and command plan locally without a GPU or Blender.

```bash
.venv/bin/python tests/test_reproduce_final.py
.venv/bin/python tests/test_settings.py
.venv/bin/python tests/test_camera_track.py
```

For a contact comparison, run [the pinned-sheet test](tests/check_shell_contact.py) first with `--particles-only` and then without it. After 90 frames it reports the fraction of water particles more than 1 cm below the sheet's lowest point. The [coupling test](tests/test_coupling.py) checks the net mass-weighted correction in a fluid–rigid density projection.

For floating bodies at rest, the expected submerged volume fraction equals the ratio of body density to water density. The [measurement script](experiments/buoyancy_check.py) estimates it by counting body samples below a waterline measured away from the bodies. At 8.0 seconds the foam ball measured 12% (expected 12%), pine block 47% (50%) and ice cube 100% (92%). This [single-frame measurement](bench/results/buoyancy_check.txt) includes discretisation error and any remaining motion.

## Benchmarks

These are archived measurements from **29–30 November 2026**, before the final scene changes. The [benchmark](scripts/bench.py) measures the [fluid-only dam break](scenes/dam_break.py) with 191,664 particles and six substeps per frame. Times exclude rendering. Each CPU baseline runs on the same host as its GPU.

| Host | CPU, one thread | CPU, all threads | GPU | Speedup over all CPU threads |
| --- | ---: | ---: | ---: | ---: |
| [Apple M4 Pro](bench/results/apple-m4-pro/backends.json) | 3,438 ms | 543.3 ms (14) | 45.7 ms, Metal | 11.9× |
| [NVIDIA A100 server](bench/results/nvidia-a100-sxm4-80gb/backends.json) | 8,824 ms | 251.4 ms (128) | 25.9 ms, CUDA | 9.7× |

In a separate 128,000-particle GPU neighbour search, the hashed grid reduced the all-pairs time from 42.14 to 2.65 ms on [M4 Pro](bench/results/apple-m4-pro/neighbours.json) and from 18.81 to 0.92 ms on [A100](bench/results/nvidia-a100-sxm4-80gb/neighbours.json).

See the [scaling plots](bench/figs/). To measure a new build, use a fresh tag, for example `.venv/bin/python scripts/bench.py all --tag my-machine-run1`. This keeps the archived data intact.

## Methods and credits

The simulation implements Position Based Fluids (Macklin and Müller, 2013), XPBD (Macklin et al., 2016), shape matching (Müller et al., 2005) and boundary sampling (Akinci et al., 2012). Surface reconstruction follows Yu and Turk (2013).

Taichi provides CPU and GPU kernels. The pipeline also uses NumPy, SciPy, scikit-image, trimesh, Blender Cycles and FFmpeg. See [asset credits](assets/CREDITS.md) for the Poly Haven models, textures and environment maps.
