# Unified GPU Particle Physics — fluid, cloth and rigid bodies, two-way coupled

ACG 2026 course project (Topic 3: Physical Simulation), individual.

All simulation algorithms are implemented from scratch on top of [Taichi](https://github.com/taichi-dev/taichi)
(used only as a GPU/CPU kernel language). Every object is made of particles that share one
position-based solver, so every pair of materials interacts in both directions:

| Component | Method | Code |
|---|---|---|
| Neighbour search | spatially hashed grid (cost independent of the scene extent), built by a GPU counting sort with our own blocked prefix scan | `acgsim/core/` |
| Fluid | Position Based Fluids (Macklin & Müller 2013): density constraint, artificial pressure, vorticity confinement, XSPH | `acgsim/physics/fluid.py` |
| Cloth | XPBD distance constraints (stretch + bending), graph-coloured parallel Gauss–Seidel in one kernel, long-range attachments, pre-stretch | `acgsim/physics/cloth.py` |
| Fracture | crack-tip tearing (lower threshold next to a tear), sharp rigid bodies that cut the cloth | `acgsim/physics/cloth.py`, `thin_shell.py` |
| Rigid bodies | particle clusters projected by shape matching (Müller et al. 2005, chunked GPU reductions); meshes voxelised with generalized winding numbers | `acgsim/physics/rigid.py`, `acgsim/geometry/` |
| Fluid ↔ rigid | rigid particles are boundary samples of the fluid density (Akinci et al. 2012) → buoyancy and splashes | `acgsim/physics/fluid.py` |
| Cloth ↔ fluid / rigid | leak-proof particle-vs-triangle contacts with Coulomb friction; cloth wetness | `acgsim/physics/thin_shell.py` |
| Solid ↔ solid | particle contacts with position-based friction | `acgsim/physics/contact.py` |
| Colliders | analytic signed distances: plane, open box, sloped tub of revolution | `acgsim/physics/colliders.py` |
| GPU execution | one kernel per solver step (ordered top-level loops), no host–GPU sync per substep | `acgsim/` |
| Rendering | anisotropic-kernel surface reconstruction (Yu & Turk 2013) on the GPU, Blender 4.2 Cycles | `render/` |
| Interaction | real-time GGUI viewer: drag, puncture, throw, pour, reset | `scripts/live.py`, `viewer/` |

## Setup (macOS / Linux)

```bash
uv venv --python 3.12 .venv && uv sync          # Taichi 1.7.4, NumPy, SciPy, scikit-image, trimesh, ...
.venv/bin/python scripts/fetch_assets.py        # CC0 HDRIs, textures and models from Poly Haven
.venv/bin/python scripts/make_dart.py           # the dart of the balloon scene (generated glTF)
```
Rendering needs Blender 4.2 LTS (`BLENDER=/path/to/blender`, default `/Applications/Blender.app/...`).

## Run

```bash
# simulate (GPU via Metal/CUDA; --arch cpu for the CPU backend), export frames, GGUI snapshots
.venv/bin/python scripts/sim.py scenes/backyard.py --frames 600 --out out/backyard --snap 60

# water surface meshes -> Cycles frames -> MP4 (60 Hz sim; step 1 = 2x slow motion at 30 fps)
.venv/bin/python scripts/make_video.py out/backyard --timeline 0:390:2,390:480:1,480:600:2 \
    --res 1920 1080 --samples 256 --out renders/backyard
.venv/bin/python scripts/bench.py all            # benchmarks and figures -> bench/{results,figs}/<gpu name>/
```

On a multi-GPU Linux server (e.g. 8×A100; Taichi picks CUDA there by itself). The A100 has no RT cores,
so Cycles renders with `--device CUDA`; `--gpus 8` runs one Blender per GPU:

```bash
rsync -a --exclude .venv --exclude out --exclude renders --exclude logs ./ server:acg-unified/
uv sync && .venv/bin/python scripts/bench.py all          # CUDA numbers -> bench/results/nvidia-a100-.../
.venv/bin/python scripts/sim.py scenes/balloon.py --frames 640 --out out/balloon
BLENDER=/path/to/blender-4.2/blender .venv/bin/python scripts/make_video.py out/balloon \
    --timeline 96:130:2,130:200:1,200:350:2,350:460:1,460:640:2 \
    --res 1920 1080 --samples 256 --gpus 8 --device CUDA --out renders/balloon_final
```

```bash
# play with a scene in real time (coarser particles for interactive rates)
.venv/bin/python scripts/live.py scenes/backyard.py --set radius=0.008
```
Left drag grabs cloth, rigid bodies or a handful of water; right drag orbits; `P` punctures the cloth
under the cursor, `F` throws a rigid body, `O` pours, `U` releases pins, `R` resets, `SPACE` pauses.

Scenes (`scenes/*.py`) are plain Python: objects, materials, scripted events and render settings.

| Scene | Shows |
|---|---|
| `backyard` | watering can fills a hammock, rubber ducks float, a corner slips and the water cascades onto the deck |
| `balloon` | a dart pops a hanging water balloon in 16× slow motion; the water keeps the balloon's shape, then falls into a wooden tub (crater, crown, Worthington jet) |
| `hammock` | minimal fluid ↔ cloth test |
| `floaters` | wood / foam float, steel sinks (rigid ↔ fluid) |
| `dam_break` | fluid only |

## Tests

```bash
.venv/bin/python tests/test_grid.py              # prefix scan, hash, hashed grid vs brute force
.venv/bin/python tests/test_cloth.py             # one-kernel cloth colouring == one launch per colour
.venv/bin/python tests/test_colliders.py         # signed distances and normals of the tub collider
.venv/bin/python tests/check_shell_contact.py    # water and a heavy box held by a pinned sheet (--particles-only: baseline)
.venv/bin/python tests/check_reconstruction.py   # reconstructed surface: orientation and volume
```

## Third-party
Taichi, NumPy, SciPy, scikit-image (marching cubes), trimesh (mesh I/O), Blender (rendering),
FFmpeg (video). Assets: Poly Haven (CC0), see `assets/CREDITS.md`.
