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


def init(arch: str = "gpu", cpu_threads: int = 0, debug: bool = False, precision: str = "f32") -> None:
    """Initialise Taichi once. `cpu_threads` only matters for arch="cpu" (0 = all cores).

    `precision` is the floating-point type of every simulation field and kernel ("float" in the
    solver code): f32, or f64 on CUDA/CPU (Metal has no doubles). Position-based velocities
    v = (x - x_prev) / dt amplify the rounding of positions by 1/dt: at 1.4 m height a float32
    position is good to 1.2e-7 m, which with dt = 1e-4 s is as large as gravity's velocity change in
    one substep, so fine, high-frame-rate runs use f64 on the A100 (half its f32 throughput).
    """
    kwargs = {}
    if arch == "cpu" and cpu_threads > 0:
        kwargs["cpu_max_num_threads"] = cpu_threads
    ti.init(
        arch=_ARCHS[arch],
        default_fp={"f32": ti.f32, "f64": ti.f64}[precision],
        default_ip=ti.i32,
        offline_cache=True,
        debug=debug,
        log_level=ti.WARN,
        **kwargs,
    )
