"""Check the demo's command plan and shot lengths without running physics or Blender."""

import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acgsim.config import parse_frames  # noqa: E402
from scenes import backyard, balloon, buoyancy, dam_obstacles  # noqa: E402


def test_final_plan():
    script = ROOT / "experiments/reproduce_final.sh"
    plan = subprocess.check_output(["bash", script, "--dry-run"], text=True)
    commands = [shlex.split(line) for line in plan.splitlines()]
    assert "renders/final/" not in plan
    shots = {"backyard": backyard.SHOTS, "balloon": balloon.SHOTS,
             "buoyancy": buoyancy.SHOTS, "dam_obstacles": dam_obstacles.shots(240)}
    sims = {Path(c[2]).stem: c for c in commands if c[1] == "scripts/sim.py"}
    assert sims.keys() == shots.keys()
    assert "fps=240" in sims["dam_obstacles"]
    assert "--export" not in sims["buoyancy"]  # its check reads frame 479, after the last shot
    assert int(sims["buoyancy"][sims["buoyancy"].index("--frames") + 1]) == 480
    counts = {}
    for cmd in commands:
        if cmd[1] != "scripts/make_video.py":
            continue
        name = Path(cmd[2]).name
        assert cmd[2] == sims[name][sims[name].index("--out") + 1]
        requested = cmd[cmd.index("--shots") + 1:cmd.index("--look")]
        assert (ROOT / cmd[cmd.index("--look") + 1]).is_file()
        spec = {s["name"]: parse_frames(s["frames"]) for s in shots[name]}
        frames = [f for shot in requested or spec for f in spec[shot]]
        assert max(frames) < int(sims[name][sims[name].index("--frames") + 1])
        counts[Path(cmd[cmd.index("--out") + 1]).name] = len(frames)
    assert counts == {"backyard": 380, "buoyancy": 228, "balloon": 899, "balloon_particles": 348,
                      "dam_obstacles": 150, "dam_replay": 162, "dam_replay_particles": 162}, counts
    film, = [c for c in commands if c[1] == "scripts/compile_film.py"]
    assert film[film.index("--shorten") + 1] == "balloon=5"
    assert film[film.index("--split") + 1] == "balloon:jet"
    assert film[film.index("--extra-split") + 1].startswith("dam_replay:replay=")
    outputs = {Path(f).name for f in commands[-1][1:-1]}
    expected = {line.split()[1] for line in (ROOT / "experiments/final.sha256").read_text().splitlines()}
    assert commands[-1][0] == "cp" and outputs == expected and len(outputs) == 7
    assert outputs == {f"{key}.mp4" for key in counts if key != "dam_replay_particles"} | {"film.mp4"}
    print("Verified four simulations, seven render passes and seven final files.")


if __name__ == "__main__":
    test_final_plan()
