import numpy as np
from scripts.mot.check_reference import compare


def test_reference_comparison_never_refits_or_hides_drift():
    rng = np.random.default_rng(42)
    pred = rng.normal(size=(3, 49, 4, 4)).astype(np.float32)
    xy = np.array([[0, 0], [1, 2], [3, 3]])
    tracks = pred[:, :, xy[:, 1], xy[:, 0]].transpose(1, 2, 0)
    exact = compare(pred, tracks, xy, atol=2e-5, rtol=2e-5)
    assert exact["passed"] and exact["max_absolute_error"] == 0
    drifted = compare(pred, tracks+1, xy, atol=2e-5, rtol=2e-5)
    assert not drifted["passed"] and drifted["rmse"] > .99
