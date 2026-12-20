"""Frame specs, strict settings merges, parameter stamps and the file formats (acgsim/config.py, export.py).

Run:  .venv/bin/python tests/test_settings.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acgsim.config import Stamp, deep_merge, parse_assignment, parse_frames, set_path  # noqa: E402
from acgsim.export import FrameWriter, frame_files, load_frame, npz_shape, read_ply, write_ply  # noqa: E402


def test_frames():
    assert parse_frames("0:6:2,6:9:1") == [0, 2, 4, 6, 7, 8]
    assert parse_frames("5") == [5] and parse_frames("3:6") == [3, 4, 5]
    assert parse_frames("0:4:1,2:6:1") == [0, 1, 2, 3, 4, 5]          # overlap kept once, in order
    assert parse_frames("10:12:1,0:2:1") == [10, 11, 0, 1]             # listed order (replays)
    try:
        parse_frames("0:10:0")
        raise AssertionError("step 0 must fail")
    except ValueError:
        pass
    print("frames ok")


def test_merge():
    base = {"water": {"density": 2.0, "absorption": (1, 1, 1)}, "props": [], "sun": None}
    out = deep_merge(base, {"water": {"density": 1.2}, "props": [{"path": "x"}], "sun": {"angle": 1}})
    assert out["water"] == {"density": 1.2, "absorption": (1, 1, 1)} and out["props"] == [{"path": "x"}]
    assert base["water"]["density"] == 2.0 and base["props"] == []  # inputs untouched
    for bad in ({"watre": {}}, {"water": {"densty": 1.0}}):
        try:
            deep_merge(base, bad)
            raise AssertionError(f"{bad} must fail")
        except KeyError:
            pass
    ww = {"whitewater": {"params": {}, "size_scale": 1.0}}
    opened = deep_merge(ww, {"whitewater": {"params": {"k_ta": 800}}})
    assert opened["whitewater"]["params"] == {"k_ta": 800}  # an empty dict is an open mapping
    try:
        deep_merge(ww, {"whitewater": {"size_scal": 2.0}})
        raise AssertionError("misspelt key next to an open mapping must fail")
    except KeyError:
        pass
    set_path(out, "water.density", 3.0)
    assert out["water"]["density"] == 3.0
    assert parse_assignment("water.absorption=[0.7, 0.9, 1.0]") == ("water.absorption", [0.7, 0.9, 1.0])
    assert parse_assignment("look=AgX - Punchy") == ("look", "AgX - Punchy")
    print("merge ok")


def test_stamp():
    with tempfile.TemporaryDirectory() as tmp:
        Stamp(tmp, {"a": 1}).check(has_files=False)
        Stamp(tmp, {"a": 1}).check(has_files=True)            # same parameters: reuse allowed
        for params, has_files in (({"a": 2}, True), ({"a": 2}, False)):
            try:
                Stamp(tmp, params).check(has_files=has_files)
                raise AssertionError("different parameters must stop the run")
            except SystemExit:
                pass
        Stamp(tmp, {"a": 2}).check(has_files=True, force=True)
        Stamp(tmp, {"a": 2}).check(has_files=True)
        assert Stamp(tmp, {"a": 2}).matches() and not Stamp(tmp, {"a": 3}).matches()
        other = Path(tmp) / "other"
        other.mkdir()
        try:
            Stamp(other, {"a": 1}).check(has_files=True)        # files of unknown provenance
            raise AssertionError("unstamped files must stop the run")
        except SystemExit:
            pass
    print("stamp ok")


def test_shots():
    """A shot's own look sits between the scene's settings and the command line's; shots may come
    from a look file."""
    from render.blender.acgblend.settings import resolve

    shot = {"name": "close", "frames": "0:10", "camera": {"mode": "static"}, "transition": "cut",
            "look": {"exposure": 1.0, "water": {"density": 3.0}}}
    scene = {"exposure": 0.2, "water": {"density": 1.2}, "shots": [shot]}
    assert resolve(scene)["exposure"] == 0.2
    cfg = resolve(scene, shot="close")
    assert cfg["exposure"] == 1.0 and cfg["water"]["density"] == 3.0
    assert resolve({}, assignments=["whitewater.params.k_ta=800"])["whitewater"]["params"] == {"k_ta": 800}
    with tempfile.TemporaryDirectory() as tmp:  # an open mapping stays open once a layer has filled it
        look = Path(tmp) / "rates.json"
        look.write_text(json.dumps({"whitewater": {"params": {"k_wc": 600}}}))
        cfg = resolve({"whitewater": {"params": {"k_ta": 800}}}, looks=[look, look])
        assert cfg["whitewater"]["params"] == {"k_ta": 800, "k_wc": 600}
        try:
            resolve({"whitewater": {"params": {"k_ta": 800}}}, assignments=["whitewater.size_scal=2"])
            raise AssertionError("a misspelt key next to an open mapping must fail")
        except KeyError:
            pass
    cfg = resolve(scene, assignments=["exposure=0.5"], shot="close")  # the command line wins
    assert cfg["exposure"] == 0.5 and cfg["water"]["density"] == 3.0
    with tempfile.TemporaryDirectory() as tmp:
        look = Path(tmp) / "shots.json"
        look.write_text(json.dumps({"shots": [dict(shot, name="wide", look={"exposure": -1.0})]}))
        assert resolve({}, looks=[look], shot="wide")["exposure"] == -1.0
        try:
            resolve(scene, looks=[look], shot="close")  # the look file replaced the scene's shot list
            raise AssertionError("a shot that is not in the list must fail")
        except KeyError:
            pass
    from render.blender.acgblend.settings import frame_settings

    base = frame_settings(resolve(scene, shot="close"), "close")
    for change in ("grade.vignette=0.5", "grade.grain=3.0"):
        assert frame_settings(resolve(scene, assignments=[change], shot="close"), "close") == base, change
    assert frame_settings(resolve(scene, assignments=["exposure=0.7"], shot="close"), "close") != base
    print("shots ok")


def test_cloth_looks():
    """Each cloth of a scene may differ from the "cloth" settings; without an entry it uses them."""
    from render.blender.acgblend.settings import cloth_settings, frame_settings, resolve

    plain = resolve({"cloth": {"stripes": [[0.0, (1, 0, 0)]], "sheen": 0.3}})
    assert plain["cloth_looks"] == [] and cloth_settings(plain, 0) == plain["cloth"]
    cfg = resolve({"cloth": {"stripes": [[0.0, (1, 0, 0)]], "sheen": 0.3},
                   "cloth_looks": [{}, {"texture": "denim_fabric", "stripes": None}]})
    assert cloth_settings(cfg, 0) == cfg["cloth"]
    second = cloth_settings(cfg, 1)
    assert second["texture"] == "denim_fabric" and second["stripes"] is None and second["sheen"] == 0.3
    assert cloth_settings(cfg, 2) == cfg["cloth"]                      # past the end of the list
    assert cfg["cloth"]["stripes"] is not None                         # the shared settings are untouched
    assert frame_settings(cfg) != frame_settings(plain)                # rendered frames depend on it
    try:
        resolve({"cloth_looks": [{"colour": (1, 0, 0)}]})
        raise AssertionError("a misspelt cloth setting must fail")
    except KeyError:
        pass
    print("cloth looks ok")


def test_files():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        v = rng.normal(size=(50, 3)).astype(np.float32)
        f = rng.integers(0, 50, size=(80, 3)).astype(np.int32)
        n = rng.normal(size=(50, 3)).astype(np.float32)
        vel = rng.normal(size=(50, 3)).astype(np.float32)
        age = rng.uniform(size=50).astype(np.float32)
        write_ply(Path(tmp) / "m.ply", v, f, n, {"velocity": vel, "age": age})
        m = read_ply(Path(tmp) / "m.ply")
        assert np.array_equal(m["vertices"], v) and np.array_equal(m["faces"], f)
        assert np.array_equal(m["normals"], n) and np.array_equal(m["velocity"], vel) and np.array_equal(m["age"], age)
        none = np.zeros((0, 3), np.float32)  # a frame without water (before the pour)
        write_ply(Path(tmp) / "e.ply", none, none.astype(np.int32), none, {"velocity": none})
        m = read_ply(Path(tmp) / "e.ply")
        assert m["vertices"].shape == m["faces"].shape == m["velocity"].shape == (0, 3)

        w = FrameWriter(Path(tmp) / "frames")
        for k in (3, 7, 12):  # sparse export
            w.put(k, {"fluid_x": np.full((k, 3), k, np.float32), "fluid_v": np.ones((k, 3), np.float16)})
        w.close()
        files = frame_files(tmp)
        assert sorted(files) == [3, 7, 12] and npz_shape(files[7], "fluid_x") == (7, 3)
        fr = load_frame(files[12])
        assert fr["fluid_v"].dtype == np.float32 and fr["fluid_x"][0, 0] == 12
        assert not list((Path(tmp) / "frames").glob("*.tmp"))
    print("files ok")


if __name__ == "__main__":
    test_frames()
    test_merge()
    test_stamp()
    test_shots()
    test_cloth_looks()
    test_files()
