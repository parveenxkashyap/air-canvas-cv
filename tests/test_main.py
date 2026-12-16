from pathlib import Path

import numpy as np
import pytest

import main as air_canvas


def test_clamp_thickness_prevents_zero_or_excessive():
    assert air_canvas.clamp_thickness(0) == air_canvas.MIN_THICKNESS
    assert air_canvas.clamp_thickness(-5) == air_canvas.MIN_THICKNESS
    assert air_canvas.clamp_thickness(25) == 25
    assert air_canvas.clamp_thickness(200) == air_canvas.MAX_THICKNESS


def test_load_headers_sorted_from_repo():
    header_dir = Path(__file__).resolve().parent.parent / "Header"
    headers = air_canvas.load_headers(header_dir)
    assert len(headers) == 4
    assert all(isinstance(img, np.ndarray) for img in headers)


def test_select_header_tool_hits_expected_slots():
    dummy_overlays = [np.zeros((125, 1280, 3), dtype=np.uint8) for _ in range(4)]

    # Below toolbar returns None
    assert air_canvas.select_header_tool(200, 150, dummy_overlays) is None

    # Red slot
    _, color_red = air_canvas.select_header_tool(220, 50, dummy_overlays)
    assert color_red == (0, 0, 255)

    # Eraser slot
    _, color_eraser = air_canvas.select_header_tool(1020, 50, dummy_overlays)
    assert color_eraser == (0, 0, 0)


def test_detect_fingers_identifies_up_and_down():
    points = [[0, 100] for _ in range(21)]
    # Thumb up (tip x < ip x)
    points[3] = [120, 100]
    points[4] = [90, 100]
    # Index up (tip y < pip y)
    points[6] = [100, 120]
    points[8] = [100, 60]
    # Middle, ring, pinky down
    for tip, pip in ((12, 10), (16, 14), (20, 18)):
        points[pip] = [100, 100]
        points[tip] = [100, 140]

    assert air_canvas.detect_fingers(points) == [1, 1, 0, 0, 0]
