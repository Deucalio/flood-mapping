"""Tests for the run summary: generalisation gap and example-tile selection."""

import math

import pandas as pd

from src.evaluate import generalisation_gap, pick_example_tiles


def metrics_frame(conv_iou, loeo):
    rows = [{"protocol": "conventional", "partition": "test", "fold": "", "iou": conv_iou},
            {"protocol": "conventional", "partition": "bolivia", "fold": "", "iou": 0.1}]
    rows += [{"protocol": "loeo", "partition": "test", "fold": e, "iou": v} for e, v in loeo.items()]
    return pd.DataFrame(rows)


def test_gap_uses_conventional_test_not_bolivia():
    gap = generalisation_gap(metrics_frame(0.8, {"A": 0.6, "B": 0.4}), n_events=2)
    assert math.isclose(gap["conventional_iou"], 0.8)
    assert math.isclose(gap["loeo_mean_iou"], 0.5)
    assert math.isclose(gap["gap"], 0.3)
    assert gap["complete"]


def test_gap_marked_partial_and_none_without_runs():
    assert not generalisation_gap(metrics_frame(0.8, {"A": 0.6}), n_events=11)["complete"]
    assert generalisation_gap(metrics_frame(0.8, {}), n_events=11) is None


def test_example_tiles_one_per_event_first():
    per_tile = pd.DataFrame({"tile_id": ["A_1", "A_2", "B_1", "C_1", "D_1"],
                             "tp": [90, 80, 10, 50, 0], "fn": [0, 0, 0, 0, 0]})
    assert pick_example_tiles(per_tile, 3) == ["A_1", "C_1", "B_1"]          # wettest per event
    assert pick_example_tiles(per_tile, 4) == ["A_1", "C_1", "B_1", "A_2"]   # then next-wettest; D has no water
