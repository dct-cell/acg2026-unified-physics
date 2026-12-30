"""Check the showcase film's clip list, timing and captions without rendering or encoding."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compile_showcase as show  # noqa: E402


def test_clips():
    """Each clip is one that the reproduction scripts make, and its original has a checksum."""
    pairs = set(re.findall(r'^\s+"(\w+)\|', (ROOT / "experiments/oral_pairs.sh").read_text(), re.M))
    final = {line.split()[1] for line in (ROOT / "experiments/final.sha256").read_text().splitlines()}
    for folder, name, _ in show.SCENES:
        assert name in pairs if folder == "pairs" else f"{name}.mp4" in final, name
    listed = {line.split()[1] for line in (ROOT / "experiments/showcase.sha256").read_text().splitlines()}
    assert listed == {f"{name}.mp4" for folder, name, _ in show.SCENES if folder == "pairs"} | {"showcase.mp4"}


def test_timing():
    lengths = [38 / 3, 7.6, 7.6, 7.3, 10.8]
    begin = show.starts(lengths)
    assert begin[0] == 0.0 and all(b > a for a, b in zip(begin, begin[1:]))
    assert abs(begin[-1] + lengths[-1] - 44.7667) < 1e-3  # the published film


def test_captions():
    import matplotlib.font_manager as fm

    font = fm.findfont(fm.FontProperties(family="DejaVu Sans"))
    for *_, materials in show.SCENES:
        img = show.caption(materials, font)
        assert img.size == show.SIZE
        x0, y0, x1, y1 = img.getchannel("A").getbbox()
        assert 55 <= x0 and x1 < 1000 and y0 > 900 and y1 <= 1025  # one label, in the lower left corner


if __name__ == "__main__":
    test_clips()
    test_timing()
    test_captions()
    print("showcase ok")
