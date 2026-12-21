"""The talk's water clip (scenes/wave.py) and its run script (experiments/oral_water.sh): the command
plan, the script run with stand-ins for Python and Blender, and the scene built coarsely and stepped.

Run:  .venv/bin/python tests/test_oral_water.py [arch]
"""

import inspect
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from acgsim.config import parse_frames  # noqa: E402
from scenes import wave  # noqa: E402
from test_oral_pairs import STUB  # noqa: E402

SCRIPT = ROOT / "experiments/oral_water.sh"


def plan(**env):
    out = subprocess.check_output(["bash", SCRIPT], text=True,
                                  env={**os.environ, "ONLY": "", "TAG": "", "RADIUS": "", "BACKYARD_SIM": "", **env})
    return [shlex.split(line) for line in out.splitlines()]


def test_plan():
    commands = plan(GPUS="8")
    sims = [c for c in commands if "scripts/sim.py" in c]
    videos = [c for c in commands if "scripts/make_video.py" in c]
    checks = [c for c in commands if "experiments/wave_check.py" in c]
    assert len(sims) == len(videos) == len(checks) == 16
    assert [c[1] for c in sims] == [f"CUDA_VISIBLE_DEVICES={g % 8}" for g in range(16)]
    later = plan(GPUS="8", ONLY="wave_[i-p]")                                           # the smaller time steps
    assert [c[1] for c in later if "scripts/sim.py" in c] == [f"CUDA_VISIBLE_DEVICES={g}" for g in range(8)]
    assert not any("backyard" in " ".join(c) for c in later)
    accepted = set(inspect.signature(wave.build).parameters)
    names = []
    for cmd in sims:
        assert cmd[cmd.index("scripts/sim.py") + 1] == "scenes/wave.py" and cmd[cmd.index("--precision") + 1] == "f64"
        build = dict(kv.split("=", 1) for kv in cmd[cmd.index("--set") + 1:])
        assert set(build) <= accepted, f"{set(build) - accepted} are no arguments of scenes/wave.py"
        assert "steps" in build, "the time step of a version is written out: the scene's default may change"
        frames = int(cmd[cmd.index("--frames") + 1])
        shot = parse_frames(wave.shots(240)[0]["frames"])
        assert max(shot) < frames and 6.0 <= len(shot) / 30.0 <= 8.0, "the shot fits the simulation and the slide"
        wave.build(**{k: float(v) if "." in v else int(v) for k, v in build.items()})   # the column fits the tank
        names.append(Path(cmd[cmd.index("--out") + 1]).name)
    assert names == [f"wave_{c}" for c in "abcdefghijklmnop"]
    assert [Path(c[c.index("--out") + 1]).name for c in videos] == names and not any("--look" in c for c in videos)
    assert [Path(c[-1]).name for c in checks] == names
    assert any("particle view is left out" in " ".join(c) for c in commands)             # no backyard simulation named

    with tempfile.TemporaryDirectory() as sim:                                            # with one: its particle view
        (Path(sim) / "scene.json").write_text("{}")
        commands = plan(GPUS="8", BACKYARD_SIM=sim)
        videos = [c for c in commands if "scripts/make_video.py" in c]
        last = videos[-1]
        assert len(videos) == 17 and last[last.index("scripts/make_video.py") + 1] == sim
        assert last[last.index("--look") + 1] == "experiments/looks/particles.json"
        assert last[last.index("--out") + 1] == "out/oral-water/clips/backyard_particles"
        only = plan(GPUS="8", BACKYARD_SIM=sim, ONLY="backyard_particles")
        assert not [c for c in only if "scripts/sim.py" in c] and len([c for c in only if "scripts/make_video.py" in c]) == 1
    only = plan(GPUS="2", ONLY="wave_[ab]", TAG="-x", RADIUS="0.004")
    sims = [c for c in only if "scripts/sim.py" in c]
    assert len(sims) == 2 and all("radius=0.004" in c and "out/oral-water-x/" in c[c.index("--out") + 1] for c in sims)
    assert not any("backyard" in " ".join(c) for c in only)
    print("plan ok: sixteen versions, eight at once; the backyard's particle view when its simulation is named")


def test_run():
    """--run with stand-ins: eight simulated at once and each rendered once it is done, a failed one left
    out and run again alone, the backyard last."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "experiments").mkdir()
        shutil.copy(SCRIPT, tmp / "experiments")
        (tmp / ".venv/bin").mkdir(parents=True)
        (tmp / "backyard").mkdir()
        (tmp / "backyard/scene.json").write_text("{}")
        for path, text in ((tmp / ".venv/bin/python", STUB), (tmp / "blender", "#!/bin/sh\nexit 0\n")):
            path.write_text(text)
            path.chmod(0o755)

        def run(**env):
            log = tmp / "log"
            log.unlink(missing_ok=True)
            env = {**os.environ, "GPUS": "8", "ONLY": "", "RADIUS": "", "TAG": "", "STUB_LOG": str(log),
                   "BLENDER": str(tmp / "blender"), "BACKYARD_SIM": str(tmp / "backyard"), **env}
            done = subprocess.run(["bash", tmp / "experiments/oral_water.sh", "--run"], env=env, text=True,
                                  capture_output=True)
            return done, [line.split() for line in log.read_text().splitlines()] if log.exists() else []

        first = "wave_[a-h]|backyard"
        done, events = run(ONLY=first, STUB_FAIL="wave_c", STUB_SLOW="wave_h")
        kinds = [e[0] for e in events]
        assert done.returncode == 1 and kinds[:8] == ["start"] * 8, done.stderr
        assert "wave_c: the simulation failed" in done.stderr
        assert [e[1] for e in events if e[0] == "video"] == [f"wave_{c}" for c in "abdefgh"] + ["backyard_particles"]
        assert events.index(["video", "wave_a"]) < events.index(["end", "wave_h"]), "rendered while the last one still ran"
        assert events.index(["end", "wave_h"]) < events.index(["video", "wave_h"])
        assert len(list((tmp / "out/oral-water").glob("*.sim.done"))) == 7
        done, events = run(ONLY=first)
        assert done.returncode == 0, done.stderr
        assert [e[1] for e in events if e[0] == "start"] == ["wave_c"]
        assert [e[1] for e in events if e[0] == "video"] == [f"wave_{c}" for c in "abcdefgh"] + ["backyard_particles"]
        assert len(list((tmp / "renders/oral_water").glob("*.mp4"))) == 9
        done, events = run(ONLY="wave_[a-k]", GPUS="2", SIMS_PER_GPU="2")       # waves of four: 4, 4, 3
        assert done.returncode == 0 and [e[0] for e in events].count("start") == 3, done.stderr   # i, j, k are new
        assert [e[1] for e in events if e[0] == "video"] == [f"wave_{c}" for c in "abcdefghijk"]
        done, events = run(ONLY="backyard_particles", BACKYARD_SIM=str(tmp / "nowhere"))
        assert done.returncode == 0 and not events and "particle view is left out" in done.stdout
    print("run ok: eight at once, each rendered when done, the failed one left out and run again alone, then the backyard")


def test_build_and_step(arch="gpu"):
    """A coarse build runs: water alone, it stays in the tank and the wave sets off."""
    import numpy as np

    from acgsim import ti_setup

    ti_setup.init(arch)
    from acgsim.world import World

    scene = wave.build(radius=0.01, height=0.6, length=0.4)
    assert scene.fluid_blocks and not scene.cloths and not scene.rigids
    usual = wave.build(radius=0.01, height=0.6, length=0.4, steps=1).params.substeps
    assert scene.params.substeps == 2 * usual and wave.build(radius=0.01, steps=3, iterations=5).params.iterations == 5
    assert scene.render["glass_tank"] and scene.render["surface"]["ghosts"] == ["tank"]
    world = World(scene)
    for _ in range(int(0.3 * scene.params.fps)):
        world.step_frame()
    x = world.x.to_numpy()[: world.n]
    hx, hy, _ = wave.HALF
    r = scene.params.radius
    assert np.isfinite(x).all() and x[:, 2].min() > -r
    assert np.abs(x[:, 0]).max() < hx + r and np.abs(x[:, 1]).max() < hy + r, "water left the tank"
    assert x[:, 0].max() > -hx + 0.4 + 0.3, "the wave did not set off"
    print(f"wave: {world.n} particles, the front at x = {x[:, 0].max():+.2f} m after 0.3 s")


if __name__ == "__main__":
    test_plan()
    test_run()
    test_build_and_step(sys.argv[1] if len(sys.argv) > 1 else "gpu")
    print("ok")
