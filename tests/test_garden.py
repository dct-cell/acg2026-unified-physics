"""Check the manual controls with no window, simulation loop or recording."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenes import backyard as yard
from viewer.garden import Camera, HandCan


def test_camera():
    cam = Camera()
    for yaw in (-0.8, 1.3, 0, 3.2):
        for pitch in (0.23, 0.6, 1.35):
            cam.pitch, cam.yaw = pitch, yaw
            cam.update((1280, 720))
            for point in (HandCan().grip, [-0.96, 0.14, 0.56], [0.04, 0.15, 0.39]):
                o, d = cam.ray(cam.screen(point))
                assert np.allclose(o + np.linalg.norm(o - point) * d, point)
    cam.reset()
    cam.update((1280, 720))
    default = cam.vp.copy()
    for index in (1, 2, 3, 4):
        cam.reset(index)
        cam.update((1280, 720))
        assert cam.preset == index % 4
        assert np.array_equal(cam.vp, default) == (index == 4)
        assert np.allclose(cam.screen(cam.target), (640, 360))
    print("Picking OK at twelve angles and four presets, including exact restore")


def test_can():
    can = HandCan()
    dt = 1 / 60
    assert can.pose(0)[2] == 0.0
    for i in range(60):
        can.advance(i * dt, dt, True, 0)
    face, direction, speed = can.pose(1.0)
    assert np.isclose(speed, yard.FLOW_SPEED) and direction[2] < 0
    assert np.allclose(face, (can.matrix() @ np.append(yard.ROSE_FACE, 1))[:3])
    can.target[0] -= 0.25
    can.advance(1.0, dt, True, 0)
    first = can.pose(1.0)[0]
    last = can.pose(1.0 + dt)[0]
    assert last[0] < first[0]
    assert np.allclose(can.pose(1.0 + dt / 2)[0], (first + last) / 2)
    assert np.allclose(can.pose(1.0 + dt / 16)[0] - first, (last - first) / 16)
    for i in range(61, 120):
        can.advance(i * dt, dt, False, 0)
    assert can.pose(2.0)[2] == 0.0
    print("Can tilt, position, moving jet and stop OK")


if __name__ == "__main__":
    test_camera()
    test_can()
