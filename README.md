# Unified Particle Simulation

**Advanced Computer Graphics 2026** · Topic 3, Physical Simulation · Individual project

Water makes a canvas hammock sag. Lift the fabric and the water shifts. Cut a hole and it drains. One GPU particle solver computes how water, cloth and rigid bodies move together in four scenes.

**[Download the full film (1080p, 1 min 36 s)](https://github.com/dct-cell/acg2026-unified-physics/releases/download/v1.0/film.mp4)** · [All seven original videos](https://github.com/dct-cell/acg2026-unified-physics/releases/tag/v1.0) · [Run the interactive demo](#run-the-interactive-demo)

https://github.com/user-attachments/assets/1a6f4dbb-c259-47ff-97e4-7ddeafb1823e

The 39-second preview includes a split screen of the water jet. The left side shows simulation particles, and the right side shows the same frames in Blender Cycles.

[Scenes](#scenes) · [How the solver works](#how-the-solver-works) · [Reproduce the film](#reproduce-the-film) · [Validation](#validation) · [Benchmarks](#benchmarks)

## Scenes

[Water balloon](#water-balloon) · [Backyard](#backyard) · [Dam break](#dam-break) · [Buoyancy](#buoyancy) · [Particle view](#particle-view)

### Water balloon

The stretched membrane recoils while the water briefly holds its shape. As the water falls into the tub, it opens a cavity. The cavity collapses and a narrow jet rises. This clip keeps the final five seconds of settling that the compilation omits.

https://github.com/user-attachments/assets/d1626e53-a5d9-4c02-aa61-35001968b23c

[Download 1080p (30.0 s)](https://github.com/dct-cell/acg2026-unified-physics/releases/download/v1.0/balloon.mp4) · [Scene code](scenes/balloon.py) · [Particle view](#particle-view)

### Backyard

A watering can pours about 17 litres onto a hammock. The water stretches the canvas and supports three rubber ducks. A scripted event releases one corner at 6.6 seconds of simulation time. The solver computes how the fabric tips and the flow carries the ducks onto the deck.

https://github.com/user-attachments/assets/eb22d5be-b772-4389-b96f-4360f61390df

[Download 1080p (12.7 s)](https://github.com/dct-cell/acg2026-unified-physics/releases/download/v1.0/backyard.mp4) · [Scene code](scenes/backyard.py) · [Try it live](#run-the-interactive-demo)

### Dam break

A wave splits around a fixed granite pillar, topples a stack of wooden blocks and lifts two ducks. Watch the blocks collide as the water rebounds from the wall.

https://github.com/user-attachments/assets/951269e1-e7f5-4f59-bc5f-f7bb731a6e0e

[Download 1080p (5.0 s)](https://github.com/dct-cell/acg2026-unified-physics/releases/download/v1.0/dam_obstacles.mp4) · [Scene code](scenes/dam_obstacles.py)

#### Quarter-speed replay

The simulation records 240 frames per second. Playing every second frame at 30 fps stretches 1.35 seconds of the wave into 5.4 seconds.

https://github.com/user-attachments/assets/88e0151e-6306-49e5-8b23-f4405da1c9b8

[Download replay in 1080p (5.4 s)](https://github.com/dct-cell/acg2026-unified-physics/releases/download/v1.0/dam_replay.mp4)

### Buoyancy

Eight objects with densities from 120 to 7,800 kg/m³ enter the tank. As the camera moves down to the waterline, compare the foam ball with the pine block and the ice cube.

https://github.com/user-attachments/assets/8c516dc2-ce96-4071-9f95-4b0e6dda0cc4

[Download 1080p (7.6 s)](https://github.com/dct-cell/acg2026-unified-physics/releases/download/v1.0/buoyancy.mp4) · [Scene code](scenes/buoyancy.py) · [Measured immersion](#validation)

### Particle view

The same balloon impact and rebound jet appear here as individual water particles, before surface reconstruction. The full film pairs this view with the shaded surface.

https://github.com/user-attachments/assets/d7a6a318-c0c8-4e9a-ab80-447a491999e6

[Download 1080p (11.6 s)](https://github.com/dct-cell/acg2026-unified-physics/releases/download/v1.0/balloon_particles.mp4) · [Surface reconstruction](render/reconstruct.py)

#### Verify the original videos

The inline players use smaller 720p copies. All seven [original files](https://github.com/dct-cell/acg2026-unified-physics/releases/tag/v1.0) are silent 1920 × 1080 H.264 videos at 30 fps. After downloading them to `renders/final/`, run this from the repository root.

```bash
(cd renders/final && shasum -a 256 -c ../../experiments/final.sha256)
```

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

### Water Garden free play

Move the can, pour wherever you like and drop ducks from the three stands. This optional viewer keeps the original Taichi solver and draws the scene in real time with OpenGL 3.3 or later. It requires the backyard assets from the setup above.

```bash
uv sync --frozen --extra play --python 3.12
.venv/bin/python scripts/play.py
```

On a Mac, double-click `Play.command` after setup. Add `--english` for English controls or `--original-scale` to use the film's 11 cm ducks. Free play defaults to 15.5 cm ducks for easier picking.

| Action | Control |
| --- | --- |
| Pour | Click the can to toggle pouring, or hold **O**. Drag it sideways and use **Q / E** to lower or raise it. |
| Move objects | Left drag a duck, the fabric or a handful of water. Click a perched duck to drop it into the hammock. |
| Make a splash | Point at the canvas and press **F** for a duck or **B** for a ball of water. |
| Cut or release the cloth | Hold **P** and move the pointer to cut. Press **C** to free one corner or **U** for all four. |
| Change view | Click **Switch view** or use **1** for overhead, **2** for side, **3** for a close-up and **0** for the original framing. Drag the background, right-drag, Shift-drag or use the arrow keys to orbit. Scroll vertically or press **W / S** to zoom. |
| Restart | **Space** pauses, **X** drains the water and refills the particle budget, **R** resets the scene and **Esc** exits. |
| Change display | **V** switches between a depth-smoothed water surface and particles. **H** hides the controls. **Tab** switches languages when the Chinese font is available. |

The film uses 1 mm particles, 72 substeps per frame and double precision for the backyard. Free play uses 6 mm particles, 16 substeps and single precision. Both use the same material parameters. One displayed simulation step advances 1/60 second, so motion slows down if the machine draws fewer than 60 frames per second. The can controls a moving emitter. Its water budget is finite and the surrounding garden props are decorative.

#### Record the interaction replay

```bash
.venv/bin/python scripts/record_garden.py --english --out renders/interactive/replay.mp4
```

This runs a 31-second sequence of simulated mouse and keyboard inputs through the viewer. The solver computes the motion on each run. The recording includes a pointer, action cues and an input replay label. It captures only the OpenGL framebuffer and has no audio. It needs a graphical session, the free play dependencies and the backyard assets.

Each unpaused step advances the simulation by 1/60 second. The encoder writes one frame per step at 30 fps, so the video shows half-speed motion. Omit `--english` for Chinese cues on a Mac with PingFang. Choose a fresh output name for each run.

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
