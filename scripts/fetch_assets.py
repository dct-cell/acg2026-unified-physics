"""Download the CC0 assets used by the renders from Poly Haven (polyhaven.com, all CC0).

    python scripts/fetch_assets.py           download what is missing
    python scripts/fetch_assets.py --check   only list what is missing (no network; exit 1 if any)

Files land in assets/{hdri,textures,models}/ (git-ignored; re-run to restore them). The dart is made
by scripts/make_dart.py; the optional sound recordings are listed by audio/library.py.
"""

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


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "acgsim-asset-fetcher"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def download(url, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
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


def missing():
    """Asset files the scenes need that are not on disk (glTF models with every buffer and image)."""
    out = [f"hdri {n}" for n, res in HDRIS.items() if not (ROOT / "assets/hdri" / f"{n}_{res}.hdr").exists()]
    out += [f"texture {n}" for n in TEXTURES if not list((ROOT / "assets/textures" / n).glob("diffuse.*"))]
    for name in MODELS:
        gltf = ROOT / "assets/models" / name / f"{name}.gltf"
        if not gltf.exists():
            out.append(f"model {name}")
            continue
        g = json.loads(gltf.read_text())
        uris = [b["uri"] for b in g.get("buffers", []) if "uri" in b] + [i["uri"] for i in g.get("images", []) if "uri" in i]
        out += [f"model {name}: {u}" for u in uris if not (gltf.parent / u).exists()]
    if not (ROOT / "assets/models/dart/dart.glb").exists():
        out.append("model dart (python scripts/make_dart.py)")
    return out


def main():
    if "--check" in sys.argv[1:]:
        gone = missing()
        for item in gone:
            print(f"missing: {item}")
        if gone:
            print("download them with: python scripts/fetch_assets.py")
            return 1
        print("all assets are there")
        return 0
    for name, res in HDRIS.items():
        info = get_json(API + name)["hdri"][res]["hdr"]
        download(info["url"], ROOT / "assets/hdri" / f"{name}_{res}.hdr")
    for name, res in TEXTURES.items():
        files = get_json(API + name)
        for key, map_name in TEXTURE_MAPS.items():
            if map_name not in files:
                continue
            fmt = "jpg" if "jpg" in files[map_name][res] else "png"
            info = files[map_name][res][fmt]
            download(info["url"], ROOT / "assets/textures" / name / f"{key}.{fmt}")
    for name, res in MODELS.items():
        info = get_json(API + name)["gltf"][res]["gltf"]
        base = ROOT / "assets/models" / name
        download(info["url"], base / f"{name}.gltf")
        for rel, inc in info.get("include", {}).items():
            download(inc["url"], base / rel)
    (ROOT / "assets/CREDITS.md").write_text(credits())
    print("done")


def credits() -> str:
    """assets/CREDITS.md: the Poly Haven assets, and the Freesound recordings the sound may use."""
    sys.path.insert(0, str(ROOT))
    from audio.library import RECORDINGS

    return ("# Third-party assets\n\nAll HDRIs, textures and models are from Poly Haven (https://polyhaven.com), "
            "licensed CC0.\n\n" + "\n".join(f"- {n}" for n in [*HDRIS, *TEXTURES, *MODELS]) + "\n\n"
            "Sound recordings (optional, see audio/library.py) are from Freesound (https://freesound.org), "
            "licensed CC0.\n\n" + "\n".join(f"- \"{r.title}\" by {r.user}, {r.url}: {r.use}"
                                            for r in RECORDINGS.values()) + "\n")


if __name__ == "__main__":
    sys.exit(main())
