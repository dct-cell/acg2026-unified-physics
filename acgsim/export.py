"""The files that connect the simulation, the post-processing tools and Blender (NumPy only, so
Blender's own Python can import it).

    <sim>/scene.json               static metadata (World.static_metadata)
    <sim>/frames/NNNNN.npz         state of frame NNNNN (World.export_frame); frames may be sparse
                                   when only the frames a video uses were exported
    <sim>/<mesh dir>/fluid_NNNNN.ply   water surface (render/reconstruct.py)

Frames are looked up by number, never by position in a directory listing.
"""

import json
import os
import queue
import threading
import zipfile
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------- simulation output
def load_meta(sim_dir) -> dict:
    return json.loads((Path(sim_dir) / "scene.json").read_text())


def frame_files(sim_dir) -> dict:
    """Frame number -> path of every exported frame."""
    return {int(p.stem): p for p in (Path(sim_dir) / "frames").glob("*.npz") if p.stem.isdigit()}


def load_frame(path) -> dict:
    """All arrays of a frame; float16 arrays (velocities) come back as float32."""
    with np.load(path) as z:
        return {k: (z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}


def npz_shape(path, key: str) -> tuple:
    """Shape of one array in an .npz, read from its .npy header only (no data is loaded)."""
    with zipfile.ZipFile(path) as z, z.open(f"{key}.npy") as fh:
        major, _ = np.lib.format.read_magic(fh)
        read_header = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        shape, _, _ = read_header(fh)
    return tuple(shape)


def save_npz(path, arrays: dict) -> None:
    """Uncompressed .npz written under a temporary name and renamed, so readers never see half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


class FrameWriter:
    """Writes frames on a background thread, so the simulation does not wait for the disk.

    The queue is short: if the disk is slower than the simulation, put() blocks instead of
    holding many multi-hundred-megabyte frames in memory.
    """

    def __init__(self, directory, depth: int = 3):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.q = queue.Queue(maxsize=depth)
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def put(self, frame: int, arrays: dict) -> None:
        if self.error:
            raise self.error
        self.q.put((frame, arrays))

    def close(self) -> None:
        self.q.put(None)
        self.thread.join()
        if self.error:
            raise self.error

    def _run(self):
        while (item := self.q.get()) is not None:
            frame, arrays = item
            try:
                save_npz(self.dir / f"{frame:05d}.npz", arrays)
            except Exception as e:  # reported by the next put() / close()
                self.error = e


# ----------------------------------------------------------------------------- meshes
def write_ply(path, verts, faces, normals=None, attributes=None) -> None:
    """Binary little-endian triangle mesh.

    Per-vertex attributes (dict name -> (n,) or (n, k) float arrays) are stored as properties
    `name` or `name_0 .. name_{k-1}`; read_ply() groups them back.
    """
    verts = np.asarray(verts, np.float32)
    faces = np.asarray(faces, np.int32)
    n, m = len(verts), len(faces)
    cols = {"x": verts[:, 0], "y": verts[:, 1], "z": verts[:, 2]}
    if normals is not None:
        normals = np.asarray(normals, np.float32)
        cols.update(nx=normals[:, 0], ny=normals[:, 1], nz=normals[:, 2])
    for name, values in (attributes or {}).items():
        values = np.asarray(values, np.float32)
        if values.ndim == 1:  # (not reshape(n, -1): an empty mesh has no columns to infer)
            values = values[:, None]
        if values.shape[1] == 1:
            cols[name] = values[:, 0]
        else:
            cols.update({f"{name}_{k}": values[:, k] for k in range(values.shape[1])})
    vdt = np.dtype([(k, "<f4") for k in cols])
    v = np.empty(n, dtype=vdt)
    for k, col in cols.items():
        v[k] = col
    f = np.empty(m, dtype=[("n", "u1"), ("i", "<i4", (3,))])
    f["n"] = 3
    f["i"] = faces
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property float {k}" for k in cols]
    header += [f"element face {m}", "property list uchar int vertex_indices", "end_header"]
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")  # renamed when whole, as in save_npz
    with open(tmp, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(v.tobytes())
        fh.write(f.tobytes())
    os.replace(tmp, path)


def read_ply(path) -> dict:
    """Mesh written by write_ply: 'vertices', 'faces', optional 'normals' and the other per-vertex
    properties by name (name_0, name_1, ... are stacked into one (n, k) array called name)."""
    with open(path, "rb") as fh:
        props, nv, nf = [], 0, 0
        while True:
            line = fh.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                nv = int(line.split()[-1])
            elif line.startswith("element face"):
                nf = int(line.split()[-1])
            elif line.startswith("property float"):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        v = np.frombuffer(fh.read(nv * 4 * len(props)), dtype=np.dtype([(p, "<f4") for p in props]), count=nv)
        f = np.frombuffer(fh.read(nf * 13), dtype=[("n", "u1"), ("i", "<i4", (3,))], count=nf)["i"]
    out = {"vertices": np.stack([v["x"], v["y"], v["z"]], 1), "faces": f.copy()}
    if "nx" in props:
        out["normals"] = np.stack([v["nx"], v["ny"], v["nz"]], 1)
    groups = {}
    for p in props:
        if p in ("x", "y", "z", "nx", "ny", "nz"):
            continue
        base, _, idx = p.rpartition("_")
        if base and idx.isdigit():
            groups.setdefault(base, []).append((int(idx), p))
        else:
            out[p] = v[p].copy()
    for base, cols in groups.items():
        out[base] = np.stack([v[p] for _, p in sorted(cols)], 1)
    return out
