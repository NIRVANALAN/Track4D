import numpy as np
from track4d.mot.visualization import project_tracks, render_video


def test_native_projection_and_mp4(tmp_path):
    points = np.array([[[0, 0, 2], [0, 0, -1], [10, 0, 1]]]*3, np.float32)
    k = np.tile(np.array([[20, 0, 16], [0, 20, 16], [0, 0, 1]]), (3, 1, 1))
    cameras = np.tile(np.eye(4), (3, 1, 1))
    uv, support = project_tracks(points, k, cameras, (32, 32))
    np.testing.assert_allclose(uv[:, 0], [[16, 16]]*3)
    np.testing.assert_array_equal(support, [[True, False, False]]*3)
    path = tmp_path/"demo.mp4"
    render_video(np.zeros((3, 32, 32, 3), np.uint8), uv, support,
        np.array([[16, 16], [4, 4], [8, 8]]), path)
    assert path.stat().st_size > 0 and path.with_suffix(".png").stat().st_size > 0
