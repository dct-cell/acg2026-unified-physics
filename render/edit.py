"""The time line of a clip joined from shots (scripts/make_video.py): where every shot starts and which
simulation frames it shows when, for the joins, the soundtrack (audio/mix.py) and the compilation
(scripts/compile_film.py). make_video.py writes it next to the clip as <clip>.edit.json:

    {"sim", "sim_fps", "fps", "length", "shots": [{"name", "frames", "start", "duration", "fade", "grade"}]}

A shot plays its simulation frames (in ascending order) one per video frame from `start` (seconds into
the clip); `fade` is the crossfade into it (0: a cut); `grade` is how its frames were graded.
"""

import json
from pathlib import Path


def shot_starts(durations, fades):
    """Start of every shot in the clip, and the clip's length: a crossfade of d seconds into a shot
    starts it d seconds before the previous one ends (the first shot's fade is ignored)."""
    starts, end = [], 0.0
    for k, (duration, fade) in enumerate(zip(durations, fades)):
        start = end - fade if k else 0.0
        starts.append(start)
        end = start + duration
    return starts, end


def fade_seconds(transition) -> float:
    """A shot's transition setting ("cut", None or seconds of crossfade) in seconds."""
    return 0.0 if transition in (None, "cut") else float(transition)


class Edit:
    def __init__(self, sim, sim_fps, fps, shots):
        """shots: [{"name", "frames", "fade", ...}] in order; start, duration and the length are derived."""
        self.sim, self.sim_fps, self.fps = str(sim), float(sim_fps), float(fps)
        self.shots = [dict(s) for s in shots]
        for s in self.shots:
            if any(b <= a for a, b in zip(s["frames"], s["frames"][1:])):
                raise ValueError(f"shot {s['name']}: its frames must ascend")
            s["duration"] = len(s["frames"]) / self.fps
        starts, self.length = shot_starts([s["duration"] for s in self.shots],
                                          [s["fade"] for s in self.shots])
        for s, start in zip(self.shots, starts):
            s["start"] = start

    def to_json(self) -> dict:
        return {"sim": self.sim, "sim_fps": self.sim_fps, "fps": self.fps, "length": self.length,
                "shots": self.shots}

    def write(self, path):
        Path(path).write_text(json.dumps(self.to_json()))

    @classmethod
    def read(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["sim"], d["sim_fps"], d["fps"], [{k: v for k, v in s.items() if k not in ("start", "duration")}
                                                      for s in d["shots"]])
