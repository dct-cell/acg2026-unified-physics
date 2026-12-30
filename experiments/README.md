# Reproduce the clips, tests and benchmarks

[Showcase clips](#showcase-clips) · [Original film](#original-film) · [Water Garden](#water-garden) · [Solver](#solver) · [Validation](#validation) · [Benchmarks](#benchmarks)

Run every command from the repository root.

## Showcase clips

| Clip | Scene | Made by |
| --- | --- | --- |
| Backyard | [backyard.py](../scenes/backyard.py) | [reproduce_final.sh](reproduce_final.sh) |
| Buoyancy | [buoyancy.py](../scenes/buoyancy.py) | [reproduce_final.sh](reproduce_final.sh) |
| Water balloon | [balloon.py](../scenes/balloon.py) | [reproduce_final.sh](reproduce_final.sh) |
| Blocks | [knockdown.py](../scenes/knockdown.py) | [oral_pairs.sh](oral_pairs.sh), version `knockdown_c` |
| Drape | [drape.py](../scenes/drape.py) | [oral_pairs.sh](oral_pairs.sh), version `drape_b` |
| Sheets | [sheets.py](../scenes/sheets.py) | [oral_pairs.sh](oral_pairs.sh), version `sheets_b` |

The scripts print their commands. Add `--run` on a Linux CUDA machine with Blender 4.2 LTS (set `BLENDER`) and the assets from `scripts/fetch_assets.py`.

```bash
ONLY='knockdown_c|drape_b|sheets_b' bash experiments/oral_pairs.sh
```

[compile_showcase.py](../scripts/compile_showcase.py) joins five of them into the 45-second film. It reads `renders/final/` and `renders/oral_pairs/`.

```bash
.venv/bin/python scripts/compile_showcase.py --out renders/showcase.mp4
```

The 1080p originals are in the [v1.2](https://github.com/dct-cell/acg2026-unified-physics/releases/tag/v1.2) and [v1.0](https://github.com/dct-cell/acg2026-unified-physics/releases/tag/v1.0) releases, with checksums in [showcase.sha256](showcase.sha256) and [final.sha256](final.sha256). [oral_water.sh](oral_water.sh) makes a further clip of water alone ([wave.py](../scenes/wave.py)).

## Original film

For all four scenes, prepare the complete set of models, textures and environment maps. Skip this step if you only want Water Garden. If you already installed the play dependencies, `--inexact` keeps them in place.

```bash
uv sync --frozen --python 3.12 --inexact
.venv/bin/python scripts/fetch_assets.py
.venv/bin/python scripts/make_dart.py
.venv/bin/python scripts/fetch_assets.py --check
```

[The script](reproduce_final.sh) combines the final settings from [rounds 7, 9 and 10](archive/README.md). Preview every command without starting a simulation or renderer.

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

The script keeps simulation data, frames and edit metadata under `out/final-demo/`, then copies the seven MP4s into `renders/reproduced/`. It stops if either directory already exists. Move prior output aside before starting a new run. It never writes to `renders/final/`. Fresh simulations and encodes can vary across systems. The [checksums](final.sha256) identify the original files only.

The seven [v1.0 film files](https://github.com/dct-cell/acg2026-unified-physics/releases/tag/v1.0) are silent 1920 × 1080 H.264 videos at 30 fps. After downloading them to `renders/final/`, run this from the repository root.

```bash
(cd renders/final && shasum -a 256 -c ../../experiments/final.sha256)
```

## Water Garden

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) on macOS or Linux with a graphical session. [Water Garden](../scripts/play.py) uses the Taichi solver and a [real-time OpenGL viewer](../viewer/garden_draw.py). It needs OpenGL 3.3 or later and runs without Blender.

From the repository root, install the optional viewer dependencies and fetch just the garden models and textures.

```bash
uv sync --frozen --extra play --python 3.12
.venv/bin/python scripts/fetch_assets.py --play
.venv/bin/python scripts/play.py --english
```

On a Mac, you can also double-click [Play.command](../Play.command) after installing uv. Allow time for Taichi to compile its kernels on the first launch. The viewer uses 15.5 cm ducks for easier picking. Add `--original-scale` to use the film's 11 cm ducks.

| Action | Control |
| --- | --- |
| Pour | Click the can to toggle pouring, or hold **O**. Drag it sideways and use **Q / E** to lower or raise it. |
| Move objects | Left drag a duck, the fabric or a handful of water. Click a perched duck to drop it into the hammock. |
| Make a splash | Point at the canvas and press **F** for a duck or **B** for a ball of water. |
| Cut or release the cloth | Hold **P** and move the pointer to cut. Press **C** to free one corner or **U** for all four. |
| Change view | Click **Switch view** or use **1** for overhead, **2** for side, **3** for a close-up and **0** for the original framing. Drag the background, right-drag, Shift-drag or use the arrow keys to orbit. Scroll vertically or press **W / S** to zoom. |
| Restart | **Space** pauses, **X** drains the water and refills the particle budget, **R** resets the scene and **Esc** exits. |
| Change display | **V** switches between a depth-smoothed water surface and particles. **H** hides the controls. **Tab** switches languages when the Chinese font is available. |

The [backyard scene](../scenes/backyard.py) in the film uses 1 mm particles, 72 substeps per frame and double precision. Free play uses 6 mm particles, 16 substeps and single precision. Both use the same material parameters. One displayed simulation step advances 1/60 second, so motion slows down if the machine draws fewer than 60 frames per second. The [manual controls](../viewer/garden.py) move the emitter with the can. Its water budget is finite and the surrounding garden props are decorative.

#### Record the interaction replay

```bash
.venv/bin/python scripts/record_garden.py --english --out renders/interactive/replay.mp4
```

The [recorder](../scripts/record_garden.py) plays a 31-second sequence of mouse and keyboard inputs through the viewer. The solver computes the motion on each run. The recording includes a pointer, action cues and an input replay label. It captures only the OpenGL framebuffer and has no audio. It needs a graphical session, the free play dependencies and the backyard assets.

Each unpaused step advances the simulation by 1/60 second. The encoder writes one frame per step at 30 fps, so the video shows half-speed motion. Omit `--english` for Chinese cues on a Mac with PingFang. Choose a fresh output name for each run.

### Basic particle viewer

The [Taichi GGUI viewer](../scripts/live.py) shows particles and meshes directly. It works with the same backyard assets. In this mode, the can pours and the ducks drop on a schedule. The following command keeps all four corners pinned until you release them.

```bash
.venv/bin/python scripts/live.py scenes/backyard.py --set radius=0.006 release=false
```

Drag with the left mouse button, orbit with the right and zoom with **W / S**. Press **P** to cut, **U** to release the cloth, **F** to throw a rigid body or **O** to toggle the emitter. **Space** pauses, **R** resets and **Esc** exits. Omit `release=false` for the scripted corner release at 6.6 seconds.

## Solver

[Each substep](../acgsim/world.py) predicts positions, builds a neighbourhood grid, iterates material and contact constraints, then updates velocities. Scene scripts schedule inputs such as object releases and pouring. The solver determines the response.

| Component | Implementation |
| --- | --- |
| [Neighbour search](../acgsim/core/grid.py) | Spatial hashing and GPU counting sort with a [blocked prefix scan](../acgsim/core/scan.py). Distance checks filter candidates from 27 neighbouring cells. |
| [Water](../acgsim/physics/fluid.py) | Position Based Fluids with XSPH velocity smoothing and vorticity confinement. Rigid samples contribute to density and receive reaction corrections. |
| [Cloth](../acgsim/physics/cloth.py) | XPBD stretch and bending constraints, graph colouring and strain-based tearing near crack tips. |
| [Thin-shell contact](../acgsim/physics/thin_shell.py) | A contact corrects the particle and the three vertices of the nearest candidate triangle. The side at the start of the substep helps prevent tunnelling. Torn triangles stop blocking water. |
| [Rigid bodies](../acgsim/physics/rigid.py) | Shape matching of mass-weighted particle clusters, [mesh sampling](../acgsim/geometry/shapes.py) and [frictional contact](../acgsim/physics/contact.py). |
| [Rendering](../render/blender/render.py) | [Anisotropic surface reconstruction](../render/reconstruct.py), marching cubes, [wet maps](../render/wetmaps.py) and Cycles shading. The optional whitewater pass is off in the final film. |

## Validation

Check the camera controls, pouring, shot lists and command plan locally without a GPU or Blender.

```bash
.venv/bin/python tests/test_garden.py
.venv/bin/python tests/test_reproduce_final.py
.venv/bin/python tests/test_settings.py
.venv/bin/python tests/test_camera_track.py
.venv/bin/python tests/test_showcase.py
```

For a short headless run without any downloaded assets, use `.venv/bin/python scripts/sim.py scenes/dam_break.py --frames 10 --arch cpu`.

For a contact comparison, run [the pinned-sheet test](../tests/check_shell_contact.py) first with `--particles-only` and then without it. After 90 frames it reports the fraction of water particles more than 1 cm below the sheet's lowest point. The [coupling test](../tests/test_coupling.py) checks the net mass-weighted correction in a fluid–rigid density projection.

For floating bodies at rest, the expected submerged volume fraction equals the ratio of body density to water density. The [measurement script](buoyancy_check.py) estimates it by counting body samples below a waterline measured away from the bodies. At 8.0 seconds the foam ball measured 12% (expected 12%), pine block 47% (50%) and ice cube 100% (92%). This [single-frame measurement](../bench/results/buoyancy_check.txt) includes discretisation error and any remaining motion.

## Benchmarks

Measured on **22 December 2026** with [bench_backends.py](../scripts/bench_backends.py) on the solver of v1.1: single precision, one GPU, without rendering, median of 5 batches. Each CPU baseline runs on the same host as its GPU.

| Milliseconds | Apple M4 Pro | NVIDIA A100 server |
| --- | ---: | ---: |
| Dam break, 191,664 particles, GPU | 47.1 | 22.4 |
| All CPU threads | 648.4 (14) | 299.5 (75) |
| One CPU thread | 5,379 | 10,792 |
| **GPU over all CPU threads** | **13.8×** | **13.3×** |
| Backyard with cloth and ducks, 41,599 particles, GPU | 43.5 | 35.1 |
| All CPU threads | 371.1 | 403.1 |
| **GPU over all CPU threads** | **8.5×** | **11.5×** |
| Neighbour search, 128,000 particles, hash grid | 2.15 | 0.74 |
| All pairs | 42.5 | 15.5 |
| **Hash grid over all pairs** | **19.8×** | **20.9×** |

Raw data: [M4 Pro](../bench/results/2026-12-22/apple-m4-pro/), [A100](../bench/results/2026-12-22/nvidia-a100-sxm4-80gb/).

### November measurements

The first measurements, from **29–30 November 2026**, before the final scene changes, are kept for reference. The [benchmark](../scripts/bench.py) measures the [fluid-only dam break](../scenes/dam_break.py) with 191,664 particles and six substeps per frame. Times exclude rendering. Each CPU baseline runs on the same host as its GPU.

| Host | CPU, one thread | CPU, all threads | GPU | Speedup over all CPU threads |
| --- | ---: | ---: | ---: | ---: |
| [Apple M4 Pro](../bench/results/apple-m4-pro/backends.json) | 3,438 ms | 543.3 ms (14) | 45.7 ms, Metal | 11.9× |
| [NVIDIA A100 server](../bench/results/nvidia-a100-sxm4-80gb/backends.json) | 8,824 ms | 251.4 ms (128) | 25.9 ms, CUDA | 9.7× |

In a separate 128,000-particle GPU neighbour search, the hashed grid reduced the all-pairs time from 42.14 to 2.65 ms on [M4 Pro](../bench/results/apple-m4-pro/neighbours.json) and from 18.81 to 0.92 ms on [A100](../bench/results/nvidia-a100-sxm4-80gb/neighbours.json).

See the [scaling plots](../bench/figs/). To measure a new build, use a fresh tag, for example `.venv/bin/python scripts/bench.py all --tag my-machine-run1`. This keeps the archived data intact.
