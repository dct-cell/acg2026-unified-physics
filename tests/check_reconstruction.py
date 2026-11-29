"""Check the anisotropic surface reconstruction on a ball of particles.

Run:  .venv/bin/python tests/check_reconstruction.py
A ball of lattice particles must give an outward-oriented closed surface whose radius matches
the volume the particles represent (N * spacing^3) for the default iso level.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "render"))
from acgsim import ti_setup  # noqa: E402

ti_setup.init("gpu")
from reconstruct import DEFAULT_ISO, DEFAULT_KERNEL, AnisotropicReconstructor  # noqa: E402


def main():
    r = 0.0045
    d = 2 * r
    g = np.arange(-0.1, 0.1, d)
    pts = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    pts = pts[np.linalg.norm(pts, axis=1) < 0.08].astype(np.float32)
    target = (len(pts) * d ** 3 * 3 / (4 * np.pi)) ** (1 / 3)
    rec = AnisotropicReconstructor(r, len(pts) + 16, (-0.3,) * 3, (0.3,) * 3, voxel=0.7 * r,
                                   kernel_scale=DEFAULT_KERNEL)
    for iso in (DEFAULT_ISO - 0.1, DEFAULT_ISO, DEFAULT_ISO + 0.1):
        v, f, n = rec.reconstruct(pts, iso=iso)
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        outward = np.mean((fn * v[f].mean(1)).sum(1) > 0)
        radius = np.linalg.norm(v, axis=1).mean()
        print(f"iso {iso:.2f}: {len(f)} triangles, outward {100 * outward:.0f}%, "
              f"radius {radius:.4f} vs volume-equivalent {target:.4f} ({100 * (radius / target - 1):+.1f}%)")


if __name__ == "__main__":
    main()
