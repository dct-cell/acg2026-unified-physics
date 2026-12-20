"""The pair scenes (knockdown, drape, sheets): their command plan, shots and build arguments,
without running physics or Blender; then each scene built coarsely and stepped a little.

Run:  .venv/bin/python tests/test_oral_pairs.py [arch]
"""

import inspect
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acgsim.config import parse_frames  # noqa: E402
from scenes import drape, knockdown, sheets  # noqa: E402

SCENES = {"knockdown": knockdown, "drape": drape, "sheets": sheets}
SCRIPT = ROOT / "experiments/oral_pairs.sh"


def plan(**env):
    out = subprocess.check_output(["bash", SCRIPT], text=True, env={**os.environ, **env})
    return [shlex.split(line) for line in out.splitlines()]


def shots_of(name, build_args):
    mod = SCENES[name]
    return mod.shots(build_args.get("fps", 240)) if name == "knockdown" else mod.SHOTS


def test_plan():
    commands = plan(GPUS="8", ONLY="", TAG="", RADIUS="")
    sims = [c for c in commands if "scripts/sim.py" in c]
    videos = [c for c in commands if "scripts/make_video.py" in c]
    assert len(sims) == len(videos) == 9
    devices = [c[1] for c in sims]
    assert devices[:8] == [f"CUDA_VISIBLE_DEVICES={g}" for g in range(8)] and devices[8] == "CUDA_VISIBLE_DEVICES=0"
    names = {}
    for cmd in sims:
        scene = Path(cmd[cmd.index("scripts/sim.py") + 1]).stem
        out = cmd[cmd.index("--out") + 1]
        assert cmd[cmd.index("--export") + 1] == "shots" and cmd[cmd.index("--precision") + 1] == "f64"
        build = dict(kv.split("=", 1) for kv in cmd[cmd.index("--set") + 1:])
        accepted = inspect.signature(SCENES[scene].build).parameters
        assert set(build) <= set(accepted), f"{out}: build() has no {sorted(set(build) - set(accepted))}"
        frames = int(cmd[cmd.index("--frames") + 1])
        last = max(f for shot in shots_of(scene, build) for f in parse_frames(shot["frames"]))
        assert last < frames, f"{out}: the shots need frame {last}, {frames} are simulated"
        names[out] = scene
    assert sorted(names.values()) == sorted(list(SCENES) * 3)
    for cmd in videos:
        assert cmd[cmd.index("scripts/make_video.py") + 1] in names
        assert (ROOT / cmd[cmd.index("--look") + 1]).is_file()
        assert cmd[cmd.index("--res") + 1:cmd.index("--res") + 3] == ["1920", "1080"]
        assert cmd[cmd.index("--gpus") + 1] == "8"
    copies = [c for c in commands if c[0] == "cp"]
    assert len({c[-1] for c in copies}) == 9 and all(c[-1].startswith("renders/oral_pairs/") for c in copies)
    # a filter, a tag and a radius for a second round or a small test
    few = plan(GPUS="2", ONLY="sheets_[ab]", TAG="-v2", RADIUS="0.004")
    few_sims = [c for c in few if "scripts/sim.py" in c]
    assert [c[c.index("--out") + 1] for c in few_sims] == ["out/oral-pairs-v2/sheets_a", "out/oral-pairs-v2/sheets_b"]
    assert all("radius=0.004" in c and not any(a.startswith("radius=0.00") and a != "radius=0.004" for a in c)
               for c in few_sims)
    print("Verified nine simulations and nine renders of three scenes.")


def test_lengths():
    """Every clip is between six and twelve seconds at 30 frames per second."""
    for name in SCENES:
        frames = sum(len(parse_frames(s["frames"])) for s in shots_of(name, {}))
        assert 180 <= frames <= 360, f"{name}: {frames / 30:.1f} s"
        print(f"{name}: {frames / 30:.1f} s")


def test_build_and_step(arch="gpu"):
    """Coarse builds run: the pile stands until the ball comes, nothing falls through cloth or floor."""
    import numpy as np

    from acgsim import ti_setup

    ti_setup.init(arch)
    from acgsim.scene import CLOTH, RIGID
    from acgsim.world import World

    for name, mod in SCENES.items():
        scene = mod.build(radius=0.006)
        materials = {"knockdown": (0, 17), "drape": (1, 17), "sheets": (3, 0)}[name]   # cloths, bodies
        assert (len(scene.cloths), len(scene.rigids)) == materials
        assert not scene.fluid_blocks and not scene.emitters          # no water anywhere
        world = World(scene)
        for _ in range(int(0.5 * scene.params.fps)):                  # half a second
            world.step_frame()
        x = world.x.to_numpy()[: world.n]
        phase = world.phase.to_numpy()[: world.n]
        assert np.isfinite(x).all() and x[:, 2].min() > -0.01, f"{name}: a particle left through the floor"
        if name in ("knockdown", "drape"):   # before the throw, or under the held cloth, the pile stands:
            com, _ = world.rigid.transforms()    # it has settled a little, not slid
            top = [b.name for b in scene.rigids].index("block2_00")
            moved = com[top] - np.asarray(scene.rigids[top].position)
            r = scene.params.radius
            assert np.hypot(moved[0], moved[1]) < r and -2.0 * r < moved[2] <= 0.0, f"the pile does not stand: {moved}"
        print(f"{name}: {world.n} particles ({int((phase == CLOTH).sum())} cloth, {int((phase == RIGID).sum())} rigid)")
    looks = sheets.build(radius=0.01).render["cloth_looks"]
    assert len(looks) == 3 and looks[0] == {} and looks[1]["tint"] != looks[2]["tint"]   # three sheets, told apart


if __name__ == "__main__":
    test_plan()
    test_lengths()
    test_build_and_step(sys.argv[1] if len(sys.argv) > 1 else "gpu")
    print("ok")
