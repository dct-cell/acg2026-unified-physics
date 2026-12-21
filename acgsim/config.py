"""Configuration helpers shared by the simulator, the post-processing tools and the Blender scripts.

Pure Python (no NumPy or Taichi), so Blender's own Python can import it.

    parse_frames("0:390:2,390:480:1")   frames of a spec, in the order listed
    deep_merge(base, override)          settings layered over defaults; unknown keys are errors
    set_path(cfg, "water.density", 1.2) one override given on the command line
    Stamp(directory, params)            parameters stored next to generated files, so a directory
                                        never mixes files made with different settings
"""

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path


def parse_frames(spec: str) -> list:
    """Frames of 'start:stop:step[,start:stop:step...]' (Python range semantics per segment).

    'a' alone is the single frame a and 'a:b' has step 1. Frames come in the order listed; a frame
    listed twice is kept once (at its first position).
    """
    frames, seen = [], set()
    for seg in spec.split(","):
        seg = seg.strip()
        if not seg:
            continue
        parts = [int(v) for v in seg.split(":")]
        if len(parts) == 1:
            parts = [parts[0], parts[0] + 1, 1]
        elif len(parts) == 2:
            parts.append(1)
        if len(parts) != 3 or parts[2] == 0:
            raise ValueError(f"bad frame segment '{seg}'")
        for f in range(*parts):
            if f not in seen:
                seen.add(f)
                frames.append(f)
    return frames


def deep_merge(base: dict, override: dict, strict: bool = True, schema: dict = None, _path: str = "") -> dict:
    """A copy of `base` with `override` merged in: nested dicts merge key by key, other values
    (numbers, lists, None) are replaced. With strict=True a key that `base` does not have is an
    error, so a misspelt setting fails loudly instead of silently changing nothing. An empty dict in
    `schema` (the defaults; `base` itself if not given) is an open mapping (e.g. per-name entries),
    whose keys are free, also once an earlier layer has filled it."""
    schema = base if schema is None else schema
    out = copy.deepcopy(base)
    for key, value in override.items():
        if strict and key not in out:
            raise KeyError(f"unknown setting '{_path}{key}'")
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            sub = schema.get(key) if isinstance(schema, dict) else None
            is_open = isinstance(sub, dict) and not sub
            out[key] = deep_merge(out[key], value, strict and not is_open, sub if isinstance(sub, dict) else {},
                                  f"{_path}{key}.")
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_path(cfg: dict, dotted: str, value) -> None:
    """cfg['a']['b'] = value for dotted = 'a.b'; every key on the way must already exist."""
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            raise KeyError(f"unknown setting '{dotted}'")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"unknown setting '{dotted}'")
    node[keys[-1]] = value


def parse_assignment(text: str):
    """'water.density=1.2' -> ('water.density', 1.2); the value is JSON, or a plain string."""
    key, _, raw = text.partition("=")
    if not key or not _:
        raise ValueError(f"expected key=value, got '{text}'")
    try:
        return key.strip(), json.loads(raw)
    except json.JSONDecodeError:
        return key.strip(), raw


def digest(obj) -> str:
    """Short, stable hash of JSON-serialisable parameters."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


class Stamp:
    """Parameters of the files in a directory (written to <directory>/<name>).

    Tools that skip files which already exist call `check(reuse=True)` first: matching parameters
    allow reuse, while different (or unknown) parameters next to existing files stop the run
    instead of silently mixing frames made with old and new settings.
    """

    def __init__(self, directory, params: dict, name: str = "params.json"):
        self.path = Path(directory) / name
        self.params = params
        self.hash = digest(params)

    def check(self, has_files: bool, force: bool = False) -> bool:
        """True if the directory was made with these parameters (its files may be reused)."""
        if self.path.exists():
            old = json.loads(self.path.read_text()).get("hash")
            if old == self.hash and not force:
                return True
            if old == self.hash or force:
                self.write()
                return False
            raise SystemExit(f"{self.path.parent} holds files made with other parameters "
                             f"({old} != {self.hash}); use another output directory, delete this one or --force")
        if has_files and not force:
            raise SystemExit(f"{self.path.parent} holds files of unknown parameters; "
                             f"use another output directory, delete this one or --force")
        self.write()
        return False

    def matches(self) -> bool:
        """Was the directory made with these parameters? (For outputs that are always rewritten whole,
        such as one JSON file: they are simply made again when this is False.)"""
        return self.path.exists() and json.loads(self.path.read_text()).get("hash") == self.hash

    def write(self) -> None:
        """Whole at once: the workers of a render start together, and one that read the file while
        another was still writing it found it empty."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}.")
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps({"hash": self.hash, "params": self.params}, indent=1, default=str))
        os.replace(tmp, self.path)
