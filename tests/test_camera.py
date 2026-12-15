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
                         (900.0, (10.0, -6.0, 5.0), (20.0, 8.0, 0.0)),
                         (1400.0, (18.0, -4.0, 5.0), (27.0, 9.0, 0.0))]:  # 오른쪽 골대, 코트 원점이 카메라 뒤 (실제 KBA)
        K, R, t, H = _cam(f, pos, look)
        cam = CAM.from_homography(H, (720, 1280))
        assert cam is not None and abs(cam.f - f) / f < 0.01, (f, cam and cam.f)
        assert np.allclose(cam.center, pos, atol=0.05), cam.center
        for side in ("left", "right"):
            rx = FIBA.rim_from_baseline if side == "left" else FIBA.length - FIBA.rim_from_baseline
            q = K @ (R @ np.array([rx, 7.5, 3.05]) + t)
            assert np.hypot(*(CAM.rim_point(cam, FIBA, side) - q[:2] / q[2])) < 1.0
            if q[2] > 0:
                assert (CAM.proj_matrix(cam) @ np.array([rx, 7.5, 3.05, 1.0]))[2] > 0, (pos, look, side)
        for x, y in ((5.0, 3.0), (23.0, 10.0), (14.0, 7.5)):  # 카메라 깊이 부호까지 같게 (앞/뒤)
            true_z = (R @ np.array([x, y, 0.0]) + t)[2]
            assert np.sign((CAM.proj_matrix(cam) @ np.array([x, y, 0.0, 1.0]))[2]) == np.sign(true_z), (pos, look, x, y)
        # 바닥 점은 H 와 같은 자리
        p = cam.project([[5.0, 3.0, 0.0]])[0]
        q = H @ np.array([5.0, 3.0, 1.0])
        assert np.hypot(*(p - q[:2] / q[2])) < 0.5


def test_ballistic_fit_recovers_3d_shot_and_shooter():
    """화면 하나의 공 자리(잡음 1px)와 림(3D)·중력으로 3D 공 길을 되찾고, 바닥 자취(림 → 슈터 곧은 선)와 공 높이로
    슈터(앞의 수비·뒤의 사람 아님)를 고른다."""
    from gtt import detect as DT

    rng = np.random.default_rng(0)
    for pos, look, rx, start in [((14.0, -9.0, 7.5), (6.0, 7.5, 0.0), FIBA.rim_from_baseline, (8.0, 5.0)),  # 윙 3점
                                 ((14.0, -9.0, 7.5), (6.0, 7.5, 0.0), FIBA.rim_from_baseline, (2.0, 1.2)),  # 코너
                                 ((14.0, -9.0, 7.5), (6.0, 7.5, 0.0), FIBA.rim_from_baseline, (4.5, 12.0)),  # 먼 쪽
                                 ((18.0, -4.0, 5.0), (27.0, 9.0, 0.0), FIBA.length - FIBA.rim_from_baseline, (20.0, 6.0))]:
        K, R, t, H = _cam(1400.0, pos, look)  # 마지막: 오른쪽 골대, 코트 원점이 카메라 뒤
        cam = CAM.from_homography(H, (720, 1280))
        P = CAM.proj_matrix(cam)
        rim = np.array([rx, 7.5, 3.05])
        p0 = np.array([start[0], start[1], 2.4])
        T = 1.0
        vz = (3.05 - 2.4 + 0.5 * 9.81 * T * T) / T
        v0 = np.array([(rim[0] - p0[0]) / T, (rim[1] - p0[1]) / T, vz])
        ts = np.arange(0.15, 0.95, 0.1)
        X = p0 + np.outer(ts, v0) + np.outer(0.5 * ts * ts, [0, 0, -9.81])
        uv = cam.project(X) + rng.uniform(-1, 1, (len(ts), 2))
        obs = np.c_[ts, uv]
        w, Tf, err = CAM.ballistic_fit(P, obs, rim, (0.6, 1.6))
        assert err < 2.0 and abs(Tf - 1.0) < 0.05, (start, Tf, err)
        w_true = v0 + np.array([0, 0, -9.81 * T])
        assert np.linalg.norm(w - w_true) / np.linalg.norm(w_true) < 0.12, (start, w, w_true)
        d = rim[:2] - p0[:2]
        u = d / np.linalg.norm(d)
        shooter = DT.Det(DT.PERSON, 0.9, (0, 0, 10, 10))
        defender = DT.Det(DT.PERSON, 0.9, (0, 0, 10, 10))
        behind = DT.Det(DT.PERSON, 0.9, (0, 0, 10, 10))
        far = DT.Det(DT.PERSON, 0.9, (0, 0, 10, 10))
        feet = [tuple(p0[:2] - 0.3 * u), tuple(p0[:2] + 1.0 * u), tuple(p0[:2] - 1.8 * u), (14.0, 3.0)]
        p, tp, info = DT.release_shooter_3d([shooter, defender, behind, far], feet, rim, w, Tf, t_lo=-1.0)
        assert p is shooter, (start, info)
        assert abs(tp - 0.0) < 0.15 and 2.0 <= info["auto_ball_z_m"] <= 2.6, (start, tp, info)
