# Unified GPU Particle Physics — fluid, cloth and rigid bodies, two-way coupled

ACG 2026 course project (Topic 3: Physical Simulation), individual.

All simulation algorithms are implemented from scratch on top of [Taichi](https://github.com/taichi-dev/taichi)
(used only as a GPU/CPU kernel language). Every object is made of particles that share one
position-based solver, so every pair of materials interacts in both directions. Around the solver sits
a production pipeline that turns a simulation into finished shots.

| Component | Method | Code |
|---|---|---|
| Neighbour search | spatially hashed grid (cost independent of the scene extent), built by a GPU counting sort with our own blocked prefix scan | `acgsim/core/` |
| Fluid | Position Based Fluids (Macklin & Müller 2013): density constraint, artificial pressure, vorticity confinement, XSPH; cohesion (water–water) and adhesion (water–solid) as separate shares of the negative pressure, ramped in over the pre-roll; optional fading of cohesion in thin filaments and optional density of the colliders' side | `acgsim/physics/fluid.py` |
| Cloth | XPBD distance constraints (stretch + bending), graph-coloured parallel Gauss–Seidel in one kernel, long-range attachments, pre-stretch | `acgsim/physics/cloth.py` |
| Fracture | crack-tip tearing (lower threshold next to a tear), sharp rigid bodies that cut the cloth | `acgsim/physics/cloth.py`, `thin_shell.py` |
| Rigid bodies | particle clusters projected by shape matching (Müller et al. 2005) with per-particle densities (a dart with a tungsten barrel), sums relative to the centre of mass; meshes voxelised with generalized winding numbers | `acgsim/physics/rigid.py`, `acgsim/geometry/` |
| Fluid ↔ rigid | rigid particles are boundary samples of the fluid density (Akinci et al. 2012) → buoyancy and splashes | `acgsim/physics/fluid.py` |
| Cloth ↔ fluid / rigid | leak-proof particle-vs-triangle contacts with Coulomb friction; cloth wetness | `acgsim/physics/thin_shell.py` |
| Solid ↔ solid | particle contacts with position-based friction | `acgsim/physics/contact.py` |
| Colliders, emitters | analytic signed distances (plane, open box, sloped tub of revolution); emitters on moving nozzles (a watering can tipped by hand, its flow following the tilt; a rose's jets from its holes, fanning out from its dome) | `acgsim/physics/colliders.py`, `acgsim/scene.py` |
| GPU execution | one kernel per solver step (ordered top-level loops), no host–GPU sync per substep; `--precision f64` for fine, fast runs | `acgsim/` |
| Water surface | anisotropic kernels (Yu & Turk 2013) on the GPU, particles mirrored across colliders, still water smoothed, thin filaments and lone particles turned into droplets | `render/reconstruct.py` |
| Whitewater (optional, off in the final looks) | spray, foam and bubbles from trapped air, wave crests and kinetic energy (Ihmsen et al. 2012), as a sequential GPU pass | `render/whitewater.py` |
| Wet surfaces | first and last wetting time per texel of the deck and the tub, per body; the shader dries them | `render/wetmaps.py` |
| Rendering | Blender 4.2 Cycles: refractive water with volume absorption (shadow and diffuse rays pass its surface), wet maps, latex coloured by its stretch; optional motion blur, bloom and a grade at encoding (off in the final looks) | `render/blender/` |
| Shots | continuous single-camera shots (keyed pan or fixed wide view) split into contiguous segments for captions and split-screen, storyboards drawn from particles | `render/camera_track.py`, `render/storyboard.py`, `scripts/make_video.py` |
| Interaction | real-time GGUI viewer: drag, puncture, throw, pour, reset | `scripts/live.py`, `viewer/` |

## Setup (macOS / Linux)

```bash
uv venv --python 3.12 .venv && uv sync          # Taichi 1.7.4, NumPy, SciPy, scikit-image, trimesh, ...
.venv/bin/python scripts/fetch_assets.py        # CC0 HDRIs, textures and models from Poly Haven (--check: what is missing)
.venv/bin/python scripts/make_dart.py           # the dart of the balloon scene (generated glTF)
```
Rendering needs Blender 4.2 LTS (`BLENDER=/path/to/blender`, default `/Applications/Blender.app/...`).

## Run

```bash
# simulate (GPU via Metal/CUDA; --arch cpu for the CPU backend), export frames, GGUI snapshots
.venv/bin/python scripts/sim.py scenes/backyard.py --frames 600 --out out/backyard --snap 60

# a quick video along a time line (60 Hz sim; step 1 = 2x slow motion at 30 fps)
.venv/bin/python scripts/make_video.py out/backyard --timeline 0:390:2,390:480:1,480:600:2 \
    --res 1920 1080 --samples 256 --out renders/backyard
.venv/bin/python scripts/bench.py all            # benchmarks and figures -> bench/{results,figs}/<gpu name>/
```

The finished clips are made of the scenes' shots (render settings `shots`: frames, camera, look,
transition). On a multi-GPU Linux server (e.g. 8×A100: no RT cores, so `--device CUDA`; `--gpus 8`
runs one process per GPU):

```bash
export BLENDER=/path/to/blender-4.2/blender
# 1. simulate in double precision, exporting only the frames the shots show
.venv/bin/python scripts/sim.py scenes/balloon.py --frames 640 --set radius=0.001 --precision f64 \
    --export shots --out out/balloon_final
# 2. check the framing in seconds, without rendering
.venv/bin/python render/storyboard.py out/balloon_final --out renders/storyboard_balloon.png
# 3. surfaces, whitewater, wet maps, Cycles, grade and joins -> renders/balloon_final.mp4
.venv/bin/python scripts/make_video.py out/balloon_final --shots --look experiments/looks/final_balloon.json \
    --res 1920 1080 --samples 512 --gpus 8 --device CUDA --out renders/balloon_final
# 4. the compilation: title, both clips with captions, simulation vs render split screen, credits
.venv/bin/python scripts/make_video.py out/balloon_final --shots impact --look experiments/looks/particles.json \
    --res 1920 1080 --samples 128 --gpus 8 --device CUDA --out renders/balloon_particles
.venv/bin/python scripts/compile_film.py --balloon renders/balloon_final --backyard renders/backyard_final \
    --particles renders/balloon_particles --split balloon:impact --author "Name" --out renders/film.mp4
```
The backyard goes the same way (`--set radius=0.001`, `experiments/looks/final_backyard.json`).
Every stage reuses finished files, and every output directory remembers the settings it was made
with: a run never mixes frames of different settings (`--force` redoes them); files are renamed into
place only when whole, so an interrupted run is simply started again. Looks change without
editing a scene: `--look a.json b.json` and `--set water.density=1.5` layer over the scene's
render settings (`render/blender/acgblend/settings.py` lists every key; unknown keys are errors).
Shots edited after the final simulation reach it without simulating again: `scripts/sim.py
scenes/balloon.py --frames 0` with that run's options and `--out` rewrites only its render settings.
`scripts/abtest.py experiments/<round>.json` renders variants side by side.

The server rounds are one command each (`experiments/*.sh`, from the repository root, with `BLENDER`
exported); every round but the last leaves a few MB to look at in `renders/ab/<round>/`:

| Round | What it does |
|---|---|
| `r0.sh` | capacity: time, GPU memory, export size and water-surface time at the target resolutions; A/B of the render fixes |
| `r1.sh` | fixed physics at 2–3 mm, whitewater and wet maps, A/B of surface treatments, whitewater, wet surfaces, caustics, motion blur |
| `r2.sh` | burst and dart checks at the final resolution, the final simulations (f64, shots' frames only), whitewater, wet maps, camera paths, storyboards; meanwhile A/B of whitewater, wet surfaces and bloom on r1's simulations; the benchmarks on the frozen code |
| `r3.sh` | the backyard simulated again (its water wets the deck), the balloon's whitewater made again (the final looks' rates), then `final.sh` |
| `r4.sh` | the scenes' current shots (framings edited after r2 need no new simulation), storyboards, every shot at half resolution, the split-screen shot as particles, a preview of the film (`AUTHOR=...`) |
| `r6.sh` | candidates for the final simulations at the radii of `final_sims.sh` (1 mm), one change each: backyard (the can's rose, canvas and deck friction, wetting, xsph, cohesion, 9 or 17 l) and balloon (xsph, cohesion); per candidate whitewater, wet maps, storyboard and numbers (`r6_metrics.py`), then keyframe sheets, preview videos and 256 vs 512 samples (~5 h, ~550 GB) |
| `r6_final.sh` | the chosen pair (`r6_final.sh B2 W0`, after their parameters became the scenes' defaults) moved into place, then `final.sh` |
| `final.sh` | every shot at 1920×1080 and `SAMPLES` (512) samples: `renders/final/{balloon,backyard,film}.mp4` (interrupted: run it again) |
| `r7.sh` | the backyard again (17 l, camera pushing in and following the cascade, no set dressing) and the studio scenes (`dam_obstacles`, `buoyancy`, `trampoline`, `viscosity` in four materials), one simulation per GPU; their clips at 1920×1080 (the viscosity runs at 960×540 for a grid), the dam break as particles, `buoyancy_check.py`, and `renders/r7/film.mp4` with the balloon of `renders/final` (~5–6 h) |
| `r8.sh` | after r7: the sheet as taut canvas, honey alone at 1920×1080, the dam break ending at 3.5 s (r7's frames, no new simulation), and `renders/r8/film.mp4` (~1.5 h) |
| `r9.sh` | after r7: the balloon simulated to 1800 frames (the jet falls back and the surface calms, the slow motion easing 16× → 4×), the backyard and the dam break rendered again with the reviewed camera and length (r7's frames), the impact and jet as particles, `renders/r9/film.mp4` (~6 h) |
| `r10.sh` | after r9: the dam break simulated at 240 frames per second, so it can be shown again four times slower with frames of its own, with a card and the split screen on the replay; `renders/r10/film.mp4` (~45 min) |

The final simulations' options live in `experiments/final_sims.sh` (`BALLOON_R`, `BACKYARD_R`: give
r4 and final the values r2 ran with). Every `scene.json` keeps the scene's build arguments and
SimParams in effect, so refreshing the render settings refuses a simulation the scene as it is now
would not make.

```bash
# play with a scene in real time (coarser particles for interactive rates)
.venv/bin/python scripts/live.py scenes/backyard.py --set radius=0.008
```
Left drag grabs cloth, rigid bodies or a handful of water; right drag orbits; `P` punctures the cloth
under the cursor, `F` throws a rigid body, `O` pours, `U` releases pins, `R` resets, `SPACE` pauses.

Scenes (`scenes/*.py`) are plain Python: objects, materials, scripted events, render settings and shots.

| Scene | Shows |
|---|---|
| `backyard` | a watering can is tipped and showers 17 l into a hammock through its rose, rubber ducks drop in and float, a corner slips off its post and the water cascades onto the deck |
| `balloon` | a dart pops a hanging water balloon in 16× slow motion; the rubber snaps back, the water keeps the balloon's shape, the dart flies through, the water falls into a wooden tub (crater, crown, Worthington jet) |
| `dam_obstacles` | studio: a dam break splits around an anchored granite pillar, topples a stack of pine blocks and floats two ducks (fluid ↔ rigid, rigid ↔ rigid) |
| `buoyancy` | studio: eight bodies from 120 to 7800 kg/m³ dropped into a tank; the light ones float as deep as their density relative to water's (`experiments/buoyancy_check.py` measures it), the dense ones sink |
| `trampoline` | studio: a 3 l ball of water bursts on a taut canvas sheet tied to four posts and runs off its edges (fluid ↔ cloth) |
| `viscosity` | studio: a duck-shaped blob of water, syrup, honey or slime (`--set 'material="honey"'`): XSPH smoothing at the rate that gives ν = xsph·h²/22, with enough substeps; honey (ν = 3×10⁻² m²/s) slumps for seconds; the water's own settings are untouched |
| `hammock` | minimal fluid ↔ cloth test |
| `floaters` | wood / foam float, steel sinks (rigid ↔ fluid) |
| `dam_break` | fluid only |

## Tests

```bash
.venv/bin/python tests/test_grid.py              # prefix scan, hash, hashed grid vs brute force
.venv/bin/python tests/test_cloth.py             # one-kernel cloth colouring == one launch per colour
.venv/bin/python tests/test_colliders.py         # signed distances and normals of the tub collider
.venv/bin/python tests/test_coupling.py          # water-solid projection conserves momentum, with and without adhesion
.venv/bin/python tests/test_rigid_frame.py       # uneven masses: free fall without drift, spin without wobble
.venv/bin/python tests/test_fluid_wall.py        # the colliders' density integrals
.venv/bin/python tests/test_emitter.py           # a moving nozzle pours what it should, at its own velocity plus the flow
.venv/bin/python tests/test_whitewater.py        # where spray, foam and bubbles appear and how they move; births and drops
.venv/bin/python tests/test_wetmaps.py           # wetting and drying times
.venv/bin/python tests/test_settings.py          # frame specs, strict settings, stamps, shot looks, file formats
.venv/bin/python tests/test_camera_track.py      # a tracked free fall stays centred, with no lag
.venv/bin/python tests/check_shell_contact.py    # water and a heavy box held by a pinned sheet (--particles-only: baseline)
.venv/bin/python tests/check_reconstruction.py   # reconstructed surface: volume, mirrors, calm water, droplets
.venv/bin/python tests/check_dart.py             # the dart crosses a ball of water and flies on (r <= 2 mm)
.venv/bin/python tests/check_burst.py            # the balloon bursts with the water keeping its shape (--radius)
```

## Third-party
Taichi, NumPy, SciPy, scikit-image (marching cubes), trimesh (mesh I/O), Blender (rendering),
FFmpeg (video), matplotlib (storyboards, DejaVu fonts). Assets: Poly Haven (CC0), see
`assets/CREDITS.md`.
