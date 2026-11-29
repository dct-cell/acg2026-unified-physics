"""Taichi initialisation shared by every entry point."""

from __future__ import annotations

import taichi as ti

_ARCHS = {
    "gpu": ti.gpu,
    "metal": ti.metal,
    "cuda": ti.cuda,
    "vulkan": ti.vulkan,
    "cpu": ti.cpu,
}


def init(arch: str = "gpu", cpu_threads: int = 0, debug: bool = False) -> None:
    """Initialise Taichi once. `cpu_threads` only matters for arch="cpu" (0 = all cores)."""
    kwargs = {}
    if arch == "cpu" and cpu_threads > 0:
        kwargs["cpu_max_num_threads"] = cpu_threads
    ti.init(
        arch=_ARCHS[arch],
        default_fp=ti.f32,
        default_ip=ti.i32,
        offline_cache=True,
        debug=debug,
        log_level=ti.WARN,
        **kwargs,
    )
