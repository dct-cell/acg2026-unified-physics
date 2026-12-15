"""Download the CC0 assets used by the renders from Poly Haven (polyhaven.com, all CC0).

    python scripts/fetch_assets.py           download what is missing
    python scripts/fetch_assets.py --play    only Water Garden models and diffuse maps
    python scripts/fetch_assets.py --check   only list what is missing (no network; exit 1 if any)

Files land in assets/{hdri,textures,models}/ (git-ignored; re-run to restore them). The dart is made
by scripts/make_dart.py.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.polyhaven.com/files/"

HDRIS = {"sunny_vondelpark": "4k", "spruit_sunrise": "4k", "studio_small_03": "2k",
         "photo_studio_loft_hall": "2k"}
TEXTURES = {"wood_planks_grey": "2k", "rough_linen": "2k", "wood_floor_deck": "2k",
            "concrete_floor_02": "2k"}
TEXTURE_MAPS = {"diffuse": "Diffuse", "rough": "Rough", "normal": "nor_gl", "disp": "Displacement"}
MODELS = {"rubber_duck_toy": "1k", "wooden_crate_01": "1k", "watering_can_metal_01": "1k", "wooden_bucket_02": "2k",
          # set dressing: close props at 2k, the background at 1k
          "garden_gloves_01": "2k", "trowel_01": "2k", "potted_plant_04": "2k", "planter_box_01": "1k",
          "planter_box_02": "1k", "potted_plant_01": "1k", "potted_plant_02": "1k", "shrub_01": "1k",
          "outdoor_table_chair_set_01": "1k"}

# The interactive viewer draws the rest of the garden procedurally.
PLAY_MODELS = ("rubber_duck_toy", "watering_can_metal_01")
PLAY_TEXTURES = ("wood_floor_deck", "rough_linen")


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "acgsim-asset-fetcher"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def download(url, dst: Path):
    if present(dst):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "acgsim-asset-fetcher"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                dst.write_bytes(r.read())
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    print(f"  fetched {dst.relative_to(ROOT)} ({dst.stat().st_size / 1e6:.1f} MB)")


def present(path):
    return path.is_file() and path.stat().st_size > 0


def missing(play=False):
    """Check local files only, including buffers and textures referenced by each glTF."""
    out = []
    if not play:
        out += [f"hdri {n}" for n, res in HDRIS.items() if not present(ROOT / "assets/hdri" / f"{n}_{res}.hdr")]
    for name in PLAY_TEXTURES if play else TEXTURES:
        folder = ROOT / "assets/textures" / name
        available = present(folder / "diffuse.jpg") if play else any(map(present, folder.glob("diffuse.*")))
        if not available:
            out.append(f"texture {name}")
    for name in PLAY_MODELS if play else MODELS:
        gltf = ROOT / "assets/models" / name / f"{name}.gltf"
        if not present(gltf):
            out.append(f"model {name}")
            continue
        g = json.loads(gltf.read_text())
        uris = [b["uri"] for b in g.get("buffers", []) if "uri" in b] + [i["uri"] for i in g.get("images", []) if "uri" in i]
        out += [f"model {name}: {u}" for u in uris if not present(gltf.parent / u)]
    if not play and not present(ROOT / "assets/models/dart/dart.glb"):
        out.append("model dart (python scripts/make_dart.py)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--play", action="store_true", help="only the assets for Water Garden free play")
    ap.add_argument("--check", action="store_true", help="list missing assets without network access")
    args = ap.parse_args()
    if args.check or args.play:
        gone = missing(args.play)
        if not gone:
            print("Water Garden assets ready" if args.play else "all assets are there")
            return 0
        if args.check:
            for item in gone:
                print(f"missing: {item}")
            print("Run python scripts/fetch_assets.py" + (" --play" if args.play else ""))
            return 1
    if not args.play:
        for name, res in HDRIS.items():
            info = get_json(API + name)["hdri"][res]["hdr"]
            download(info["url"], ROOT / "assets/hdri" / f"{name}_{res}.hdr")
    for name in PLAY_TEXTURES if args.play else TEXTURES:
        res = TEXTURES[name]
        if args.play and present(ROOT / "assets/textures" / name / "diffuse.jpg"):
            continue
        files = get_json(API + name)
        for key, map_name in TEXTURE_MAPS.items():
            if map_name not in files or (args.play and key != "diffuse"):
                continue
            fmt = "jpg" if "jpg" in files[map_name][res] else "png"
            info = files[map_name][res][fmt]
            download(info["url"], ROOT / "assets/textures" / name / f"{key}.{fmt}")
    for name in PLAY_MODELS if args.play else MODELS:
        res = MODELS[name]
        info = get_json(API + name)["gltf"][res]["gltf"]
        base = ROOT / "assets/models" / name
        download(info["url"], base / f"{name}.gltf")
        for rel, inc in info.get("include", {}).items():
            download(inc["url"], base / rel)
    if args.play:
        gone = missing(play=True)
        if gone:
            raise SystemExit("Missing after download: " + ", ".join(gone))
    else:
        (ROOT / "assets/CREDITS.md").write_text(credits())
    print("done")


def credits() -> str:
    """assets/CREDITS.md: the Poly Haven assets."""
    return ("# Third-party assets\n\nAll HDRIs, textures and models are from Poly Haven (https://polyhaven.com), "
            "licensed CC0.\n\n" + "\n".join(f"- {n}" for n in [*HDRIS, *TEXTURES, *MODELS]) + "\n")


if __name__ == "__main__":
    sys.exit(main())
