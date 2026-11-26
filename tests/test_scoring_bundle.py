import numpy as np
import pytest
from track4d.scoring_bundle import selected_queries, score
from scripts.eval.replay_scoring_bundle import check_metrics


def test_reference_check_tolerances_are_explicit_and_metric_specific():
    actual = dict(epe=0.2 + 1.2e-5, apd=0.8 - 1.7e-4)
    expected = dict(epe=0.2, apd=0.8)
    with pytest.raises(AssertionError):
        check_metrics(actual, expected, epe_atol=1e-6, apd_atol=1e-6, context="strict")
    check_metrics(actual, expected, epe_atol=2e-5, apd_atol=2e-4, context="cross CPU")
    with pytest.raises(AssertionError):
        check_metrics(actual, expected, epe_atol=1e-6, apd_atol=2e-4, context="EPE remains strict")
    with pytest.raises(AssertionError):
        check_metrics(dict(epe=0.2, apd=0.799), expected,
                      epe_atol=2e-5, apd_atol=2e-4, context="larger drift")


def test_selected_queries_preserve_occluded_timestamps_and_nearest_rounding():
    gt = dict(
        num_frames=49,
        image_hw=(2, 4),
        visibility=np.ones((49, 3), bool),
        tracks_uv=np.tile(
            np.array([[1.0, 0.0], [3.0, 1.0], [4.0, 1.0]], np.float32)[None], (49, 1, 1)
        ),
        tracks_xyz_world=np.ones((49, 3, 3), np.float32),
    )
    gt["visibility"][1:] = False
    pred = np.arange(49 * 2 * 4 * 3, dtype=np.float32).reshape(49, 2, 4, 3)
    target, result, xy = selected_queries(gt, pred)
    np.testing.assert_array_equal(xy, [[1, 0], [3, 1]])
    np.testing.assert_array_equal(result, pred[:, [0, 1], [1, 3]])
    assert target.shape == (49, 2, 3)


def test_saved_query_sim3_scores_and_dynamic_partition():
    rng = np.random.default_rng(42)
    gt = rng.normal(size=(49, 20, 3)).astype(np.float32)
    gt[:, :, 2] += 4
    pred = 2 * gt + np.array([1, 2, 3], np.float32)
    result = score(gt, pred, np.array([100, 100, 20, 20], np.float32))
    assert result["all"]["epe"] < 1e-5 and result["all"]["apd"] == 1
    assert result["dynamic"]["epe"] < 1e-5
