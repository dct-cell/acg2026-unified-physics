# Unified Particle Simulation

One GPU particle solver for water, cloth and rigid bodies, with two-way coupling between all of them.

*Advanced Computer Graphics 2026 · Topic 3, Physical Simulation · Individual project*

**[Website](https://dct-cell.github.io/acg2026-unified-physics/)** · **[Film (45 s)](https://dct-cell.github.io/acg2026-unified-physics/media/film.mp4)** · **[Play Water Garden](#play-water-garden)**

[![A watering can fills a hammock while rubber ducks float in it](https://dct-cell.github.io/acg2026-unified-physics/media/film.jpg)](https://dct-cell.github.io/acg2026-unified-physics/)

## Scenes

Click a clip to watch it in 1080p.

<table>
<tr>
<td width="33%"><a href="https://dct-cell.github.io/acg2026-unified-physics/media/backyard.mp4"><img src="https://dct-cell.github.io/acg2026-unified-physics/media/preview/backyard.webp" alt="Backyard" width="100%"></a><br><b>Backyard</b> · <a href="scenes/backyard.py">code</a><br>water ↔ cloth ↔ rigid</td>
<td width="33%"><a href="https://dct-cell.github.io/acg2026-unified-physics/media/blocks.mp4"><img src="https://dct-cell.github.io/acg2026-unified-physics/media/preview/blocks.webp" alt="Blocks" width="100%"></a><br><b>Blocks</b> · <a href="scenes/knockdown.py">code</a><br>rigid ↔ rigid</td>
<td width="33%"><a href="https://dct-cell.github.io/acg2026-unified-physics/media/buoyancy.mp4"><img src="https://dct-cell.github.io/acg2026-unified-physics/media/preview/buoyancy.webp" alt="Buoyancy" width="100%"></a><br><b>Buoyancy</b> · <a href="scenes/buoyancy.py">code</a><br>water ↔ rigid</td>
</tr>
<tr>
<td width="33%"><a href="https://dct-cell.github.io/acg2026-unified-physics/media/drape.mp4"><img src="https://dct-cell.github.io/acg2026-unified-physics/media/preview/drape.webp" alt="Drape" width="100%"></a><br><b>Drape</b> · <a href="scenes/drape.py">code</a><br>rigid ↔ cloth</td>
<td width="33%"><a href="https://dct-cell.github.io/acg2026-unified-physics/media/sheets.mp4"><img src="https://dct-cell.github.io/acg2026-unified-physics/media/preview/sheets.webp" alt="Sheets" width="100%"></a><br><b>Sheets</b> · <a href="scenes/sheets.py">code</a><br>cloth ↔ cloth</td>
<td width="33%"><a href="https://dct-cell.github.io/acg2026-unified-physics/media/balloon.mp4"><img src="https://dct-cell.github.io/acg2026-unified-physics/media/preview/balloon.webp" alt="Water balloon" width="100%"></a><br><b>Water balloon</b> · <a href="scenes/balloon.py">code</a><br>rigid → shell → water</td>
</tr>
</table>

## Play Water Garden

Pour water into a hammock, drop ducks, cut the cloth. The solver runs live on your GPU ([31 s recording](https://dct-cell.github.io/acg2026-unified-physics/media/water-garden.mp4)).
You need macOS or Linux and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/dct-cell/acg2026-unified-physics.git && cd acg2026-unified-physics
uv sync --frozen --extra play --python 3.12
.venv/bin/python scripts/fetch_assets.py --play
.venv/bin/python scripts/play.py --english
```

| Key | Action | Key | Action |
| --- | --- | --- | --- |
| **O** | Pour (drag the can to move it) | **P** | Cut the cloth |
| **F** | Drop a duck | **C** | Release a corner |
| **B** | Throw a ball of water | **V** | Show the particles |

**R** resets. On a Mac, [Play.command](Play.command) does all of this with a double-click. [All controls](experiments/README.md#water-garden)

## How it works

Every material is made of particles. Each [substep](acgsim/world.py) predicts positions, finds neighbours, solves all constraints together, then updates velocities.

| Part | Method |
| --- | --- |
| [Water](acgsim/physics/fluid.py) | Position Based Fluids: keep the density |
| [Cloth](acgsim/physics/cloth.py) | XPBD: keep the edge lengths, with tearing |
| [Rigid bodies](acgsim/physics/rigid.py) | Shape matching: fit one position and one rotation |
| [Water ↔ rigid](acgsim/physics/fluid.py) | Rigid particles count in the water's density, and both sides are corrected |
| [Cloth contact](acgsim/physics/thin_shell.py) | Particles collide with triangles, and the three vertices take the reaction |
| [Neighbours](acgsim/core/grid.py) | Spatial hash, rebuilt on the GPU every substep |
| [Rendering](render/) | Blender Cycles for the clips, [OpenGL](viewer/garden_draw.py) for Water Garden |

## Results

- **Cloth holds water.** Water below a pinned sheet after 1.5 s drops from 64.5% (vertex contact) to 1.1% (triangle contact).
- **Things float without a buoyancy force.** A pine block at half the density of water sits 47% under water. Theory says 50%.
- **Fast on a GPU.** 13.8× faster than 14 CPU threads on an Apple M4 Pro, 13.3× faster than 75 threads on an NVIDIA A100 server (191,664 water particles).

[Reproduce the clips, tests and benchmarks](experiments/README.md)

## Credits

Position Based Fluids (Macklin and Müller 2013), XPBD (Macklin et al. 2016), shape matching (Müller et al. 2005), boundary particles (Akinci et al. 2012), unified particle physics (Macklin et al. 2014), surface reconstruction (Yu and Turk 2013). Built with [Taichi](https://www.taichi-lang.org/) and [Blender](https://www.blender.org/). Models, textures and skies are CC0 from [Poly Haven](assets/CREDITS.md).
