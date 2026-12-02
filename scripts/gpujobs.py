"""Run shell commands on several GPUs: one command at a time per GPU, from a shared queue."""

import os
import queue
import subprocess
import threading
from pathlib import Path

BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")


def blender(script, *args) -> list:
    """Command line of a headless Blender running `script` with `args`. An exception in the script
    fails the job (by default Blender would still exit with 0)."""
    return [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P", script, "--", *args]


def describe(cmd) -> str:
    """Short name of a job for the log: the script it runs on which simulation, the shot, the frames
    (how many, for a list) and the output."""
    script = next((k for k, c in enumerate(cmd) if c.endswith(".py")), 0)  # what runs, not the interpreter
    opts = dict(zip(cmd, cmd[1:]))
    first = cmd[script + 1] if script + 1 < len(cmd) else "-"
    parts = [Path(cmd[script]).name, opts.get("--sim", "" if first.startswith("-") else first)]
    if "--shot" in opts:
        parts.append(f"shot {opts['--shot']}")
    if "--frames" in opts:
        spec = opts["--frames"]
        parts.append(f"frames {spec}" if "," not in spec else f"{spec.count(',') + 1} frames")
    if "--out" in opts:
        parts.append(f"-> {opts['--out']}")
    return " ".join(p for p in parts if p)


class GpuPool:
    def __init__(self, gpus: int, dry_run: bool = False):
        self.gpus, self.dry_run = gpus, dry_run
        self.jobs, self.failed = queue.Queue(), []
        given = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
        self.devices = given if len(given) >= gpus else [str(g) for g in range(gpus)]  # e.g. GPUs 3-7 of 8

    def add(self, cmd, log: Path = None):
        """Queue a command; its output goes to `log` (or to this terminal)."""
        self.jobs.put(([str(c) for c in cmd], log))

    def run(self):
        """Run everything queued (CUDA_VISIBLE_DEVICES selects each worker's GPU, out of the ones it
        lists if it is set); raise if a job failed."""
        threads = [threading.Thread(target=self._worker, args=(g,)) for g in range(self.gpus)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if self.failed:
            failed, self.failed = self.failed, []
            raise SystemExit("failed jobs:\n" + "\n".join(failed))

    def _worker(self, gpu: int):
        while True:
            try:
                cmd, log = self.jobs.get_nowait()
            except queue.Empty:
                return
            print(f"[gpu {self.devices[gpu]}] {describe(cmd)}" + (f" (log {log})" if log else ""), flush=True)
            if self.dry_run:
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=self.devices[gpu]) if self.gpus > 1 else None
            if log:
                log.parent.mkdir(parents=True, exist_ok=True)
                with open(log, "w") as fh:
                    code = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
            else:
                code = subprocess.run(cmd, env=env).returncode
            if code:
                self.failed.append(f"{' '.join(cmd[:4])} ... (exit {code})" + (f", log {log}" if log else ""))
