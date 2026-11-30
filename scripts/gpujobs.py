"""Run shell commands on several GPUs: one command at a time per GPU, from a shared queue."""

import os
import queue
import subprocess
import threading
from pathlib import Path


class GpuPool:
    def __init__(self, gpus: int, dry_run: bool = False):
        self.gpus, self.dry_run = gpus, dry_run
        self.jobs, self.failed = queue.Queue(), []

    def add(self, cmd, log: Path = None):
        """Queue a command; its output goes to `log` (or to this terminal)."""
        self.jobs.put(([str(c) for c in cmd], log))

    def run(self):
        """Run everything queued (CUDA_VISIBLE_DEVICES selects each worker's GPU); raise if a job failed."""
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
            script = next((k for k, c in enumerate(cmd) if c.endswith(".py")), 0)  # what runs, not the interpreter
            name = " ".join([Path(cmd[script]).name] + cmd[script + 1:script + 4])
            print(f"[gpu {gpu}] {name} ..." + (f" -> {log}" if log else ""), flush=True)
            if self.dry_run:
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)) if self.gpus > 1 else None
            if log:
                log.parent.mkdir(parents=True, exist_ok=True)
                with open(log, "w") as fh:
                    code = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
            else:
                code = subprocess.run(cmd, env=env).returncode
            if code:
                self.failed.append(f"{' '.join(cmd[:4])} ... (exit {code})" + (f", log {log}" if log else ""))
