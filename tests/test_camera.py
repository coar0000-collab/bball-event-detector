import numpy as np

from gtt import camera as CAM
from gtt.court import FIBA


def _cam(f=1400.0, pos=(14.0, -9.0, 7.5), look=(8.0, 7.5, 0.0), w=1280, h=720):
    """코트 좌표(x 길이, y 너비, z 위) 카메라 → (K, R, t, H)."""
    c = np.array(pos, float)
    fwd = np.array(look, float) - c
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])  # 카메라 x 오른쪽, y 아래, z 앞
    t = -R @ c
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    H = K @ np.c_[R[:, 0], R[:, 1], t]
    return K, R, t, H / H[2, 2]


def test_camera_from_floor_homography_projects_rim():
    """바닥 H 하나에서 초점 거리·카메라 위치를 되찾아 높이 3.05m 림을 화면에 찍는다 (득점 순간 찾기에 림 자리가 필요)."""
    for f, pos, look in [(1400.0, (14.0, -9.0, 7.5), (8.0, 7.5, 0.0)), (2600.0, (14.0, -12.0, 9.0), (4.0, 7.0, 0.0)),
                         (900.0, (10.0, -6.0, 5.0), (20.0, 8.0, 0.0))]:
        K, R, t, H = _cam(f, pos, look)
        cam = CAM.from_homography(H, (720, 1280))
        assert cam is not None and abs(cam.f - f) / f < 0.01, (f, cam and cam.f)
        assert np.allclose(cam.center, pos, atol=0.05), cam.center
        for side in ("left", "right"):
            rx = FIBA.rim_from_baseline if side == "left" else FIBA.length - FIBA.rim_from_baseline
            q = K @ (R @ np.array([rx, 7.5, 3.05]) + t)
            assert np.hypot(*(CAM.rim_point(cam, FIBA, side) - q[:2] / q[2])) < 1.0
        # 바닥 점은 H 와 같은 자리
        p = cam.project([[5.0, 3.0, 0.0]])[0]
        q = H @ np.array([5.0, 3.0, 1.0])
        assert np.hypot(*(p - q[:2] / q[2])) < 0.5
