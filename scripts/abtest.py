"""A/B comparisons of looks, reconstruction settings or simulation variants on a few keyframes.

    python scripts/abtest.py experiments/r0_looks.json --gpus 8

An experiment file names simulations with their keyframes and a list of variants:

    {
      "name": "r0_looks", "res": [960, 540], "samples": 128,
      "sims": {"balloon": {"path": "out/balloon", "frames": [150, 430], "crop": [0.3, 0.2, 0.7, 0.8]}},
      "mesh": {"dir": "mesh_ab", "params": {}},
      "variants": [
        {"name": "old look", "set": ["water.shadows=tinted"]},
        {"name": "caustics", "set": ["water.shadows=caustics"], "samples": 256},
        {"name": "smoother", "mesh": {"dir": "mesh_smooth30", "params": {"smooth": 30}}},
        {"name": "new sim", "sims": {"balloon": "out/balloon_v2"}, "only": ["balloon"]}
      ]
    }

Variant keys: name, look (JSON files), set (render settings), mesh (water surface directory and
render/reconstruct.py parameters), sims (other simulation directories), only (subset of sims),
res, samples. Missing water surfaces are reconstructed first, then every (variant, simulation)
pair is rendered by one Blender process, spread over the GPUs. The result in renders/ab/<name>/:
sheet_<sim>.jpg (rows = keyframes, columns = variants, each cell labelled with its render time),
sheet_<sim>_crop.jpg (the "crop" region at full resolution) and summary.txt.
"""

import argparse
import json
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
CELL_W = 640


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def recon_flags(params: dict) -> list:
    """{"calm_blur": 1.5, "ghosts": ["deck", "tub"], "isotropic": true} -> render/reconstruct.py flags."""
    flags = []
    for k, v in params.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            flags += [flag] if v else []
        elif isinstance(v, (list, tuple)):
            flags += [flag, *(str(x) for x in v)]
        else:
            flags += [flag, str(v)]
    return flags


class GpuPool:
    """Runs shell commands, one at a time per GPU, from a shared queue."""

    def __init__(self, gpus: int, dry_run: bool):
        self.gpus, self.dry_run = gpus, dry_run
        self.jobs, self.failed = queue.Queue(), []

    def add(self, cmd, log: Path):
        self.jobs.put((cmd, log))

    def run(self):
        threads = [threading.Thread(target=self._worker, args=(g,)) for g in range(self.gpus)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if self.failed:
            raise SystemExit("failed jobs (see their logs):\n" + "\n".join(str(f) for f in self.failed))

    def _worker(self, gpu: int):
        while True:
            try:
                cmd, log = self.jobs.get_nowait()
            except queue.Empty:
                return
            print(f"[gpu {gpu}] {' '.join(str(c) for c in cmd[:6])} ... -> {log.name}", flush=True)
            if self.dry_run:
                continue
            log.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)) if self.gpus > 1 else None
            with open(log, "w") as fh:
                if subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, env=env).returncode:
                    self.failed.append(log)


def plan(exp: dict):
    """(reconstruction jobs, render jobs) of an experiment."""
    recon, renders = {}, []
    slugs = [slug(v["name"]) for v in exp["variants"]]
    if len(set(slugs)) != len(slugs):
        raise SystemExit(f"variant names must differ in letters and digits: {slugs}")
    base_mesh = exp.get("mesh", {"dir": "mesh_ab", "params": {}})
    for var in exp["variants"]:
        mesh = var.get("mesh", base_mesh)
        for key, sim in exp["sims"].items():
            if "only" in var and key not in var["only"]:
                continue
            path = var.get("sims", {}).get(key, sim["path"])
            rkey = (path, mesh["dir"])
            if rkey in recon and recon[rkey]["params"] != mesh.get("params", {}):
                raise SystemExit(f"two variants use {path}/{mesh['dir']} with different reconstruction parameters")
            recon.setdefault(rkey, {"params": mesh.get("params", {}), "frames": set()})["frames"].update(sim["frames"])
            renders.append({"variant": var, "sim": key, "path": path, "mesh_dir": mesh["dir"], "frames": sim["frames"]})
    return recon, renders


def contact_sheet(out: Path, exp: dict, key: str, cells: dict, times: dict, crop=None):
    from PIL import Image, ImageDraw, ImageFont

    names = [v["name"] for v in exp["variants"] if (v["name"], key) in cells]
    frames = exp["sims"][key]["frames"]
    images = [cells[(n, key)] / f"{f:05d}.png" for n in names for f in frames]
    images = [p for p in images if p.exists()]
    if not images:
        return
    w0, h0 = Image.open(images[0]).size
    if crop:
        box = (int(crop[0] * w0), int(crop[1] * h0), int(crop[2] * w0), int(crop[3] * h0))
        aspect = (box[3] - box[1]) / (box[2] - box[0])
    else:
        box, aspect = None, h0 / w0
    cw, ch, bar = CELL_W, int(CELL_W * aspect), 26
    font = ImageFont.load_default(size=17)
    sheet = Image.new("RGB", (cw * len(names), (ch + bar) * len(frames)), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for col, name in enumerate(names):
        for row, f in enumerate(frames):
            x, y = col * cw, row * (ch + bar)
            path = cells[(name, key)] / f"{f:05d}.png"
            if path.exists():
                img = Image.open(path).convert("RGB")
                img = img.crop(box) if box else img
                sheet.paste(img.resize((cw, ch), Image.LANCZOS), (x, y + bar))
            t = times.get((name, key, f))
            label = f"{name}  |  frame {f}" + (f"  |  {t:.0f} s" if t is not None else "  |  missing")
            draw.text((x + 8, y + 4), label, fill=(235, 235, 235), font=font)
    target = out / (f"sheet_{key}_crop.jpg" if crop else f"sheet_{key}.jpg")
    sheet.save(target, quality=88)
    print(f"-> {target}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("experiment")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--device", default="METAL" if platform.system() == "Darwin" else "CUDA")
    ap.add_argument("--dry-run", action="store_true", help="print the jobs only")
    args = ap.parse_args()

    exp = json.loads(Path(args.experiment).read_text())
    out = ROOT / "renders" / "ab" / exp["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "experiment.json").write_text(json.dumps(exp, indent=1))
    recon, renders = plan(exp)
    t0 = time.perf_counter()

    pool = GpuPool(args.gpus, args.dry_run)
    for (path, mesh_dir), job in recon.items():
        frames = ",".join(str(f) for f in sorted(job["frames"]))
        pool.add([sys.executable, ROOT / "render/reconstruct.py", path, "--frames", frames, "--out", mesh_dir,
                  "--skip-existing", *recon_flags(job["params"])], out / "logs" / f"recon_{slug(path)}_{mesh_dir}.log")
    pool.run()
    t_recon = time.perf_counter() - t0

    cells = {}
    for job in renders:
        var = job["variant"]
        target = out / slug(var["name"]) / job["sim"]
        cells[(var["name"], job["sim"])] = target
        cmd = [BLENDER, "-b", "--factory-startup", "-P", ROOT / "render/blender/render.py", "--",
               "--sim", job["path"], "--frames", ",".join(str(f) for f in job["frames"]),
               "--samples", var.get("samples", exp.get("samples", 128)), "--res", *var.get("res", exp.get("res", [960, 540])),
               "--out", target, "--device", args.device, "--mesh-dir", job["mesh_dir"], "--skip-existing"]
        cmd += ["--look", *var["look"]] if var.get("look") else []
        cmd += ["--set", *var["set"]] if var.get("set") else []
        pool.add(cmd, out / "logs" / f"{slug(var['name'])}_{job['sim']}.log")
    pool.run()
    if args.dry_run:
        return

    times = {}
    for job in renders:
        log = out / "logs" / f"{slug(job['variant']['name'])}_{job['sim']}.log"
        for m in re.finditer(r"\[render\] frame (\d+) done in ([\d.]+)s", log.read_text() if log.exists() else ""):
            times[(job["variant"]["name"], job["sim"], int(m.group(1)))] = float(m.group(2))
    for key, sim in exp["sims"].items():
        contact_sheet(out, exp, key, cells, times)
        if sim.get("crop"):
            contact_sheet(out, exp, key, cells, times, crop=sim["crop"])

    lines = [f"experiment {exp['name']}: reconstruction {t_recon:.0f} s, total {time.perf_counter() - t0:.0f} s", ""]
    for var in exp["variants"]:
        ts = [t for (name, _, _), t in times.items() if name == var["name"]]
        mean = f"{sum(ts) / len(ts):.1f} s/frame" if ts else "no frames"
        lines.append(f"{var['name']:28s} {mean:16s} " + json.dumps({k: v for k, v in var.items() if k != "name"}))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
