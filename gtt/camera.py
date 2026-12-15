"""바닥 H 하나에서 카메라(초점 거리·자세·위치)를 되찾아 바닥 위 3D 점(림 등)을 화면에 찍는다.

코트 바닥 H 는 바닥(z=0) 점만 옮긴다. 림(높이 3.05m)·공처럼 떠 있는 점은 카메라가 있어야 한다. 화소가 정사각형이고
화면 가운데가 광축이라고 보면 H = K [r1 r2 t] 에서 r1 ⊥ r2, |r1| = |r2| 두 조건으로 초점 거리 f 가 나온다 (Zhang).
렌즈 휨은 편 화면(lens.undistort) 기준 H 를 쓰면 된다. 득점 순간(공이 림을 지남)을 찾을 때 림 자리를 화면에 찍는 데 쓴다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RIM_HEIGHT = 3.05


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    up: float  # 코트 z 축에서 위쪽 부호 (+1/-1): 카메라가 바닥 위에 있는 쪽

    @property
    def f(self) -> float:
        return float(self.K[0, 0])

    @property
    def center(self) -> np.ndarray:
        """카메라 위치 (코트 좌표 x, y, 높이 m)."""
        c = -self.R.T @ self.t
        return np.array([c[0], c[1], c[2] * self.up])

    def project(self, pts) -> np.ndarray:
        """코트 점 (x, y, 높이 m) 들 → 화면 (u, v)."""
        P = np.atleast_2d(np.asarray(pts, float)).copy()
        P[:, 2] *= self.up
        q = (self.K @ (self.R @ P.T + self.t[:, None])).T
        return q[:, :2] / q[:, 2:3]


def from_homography(H: np.ndarray, shape, cx: float | None = None, cy: float | None = None) -> Camera | None:
    """코트 바닥 → 화면 H 와 화면 크기 (h, w, ...) 로 카메라. 초점 거리를 못 구하면(H 가 거의 정면·평행) None."""
    h, w = shape[:2]
    cx = w / 2.0 if cx is None else cx
    cy = h / 2.0 if cy is None else cy
    H = np.asarray(H, float) / np.linalg.norm(np.asarray(H, float)[:, 0])
    g = [np.array([H[0, i] - cx * H[2, i], H[1, i] - cy * H[2, i]]) for i in range(3)]
    z = H[2, :]
    # u = 1/f²:  r1·r2 = 0 → (g1·g2) u = -z1 z2 ;  |r1|² = |r2|² → (|g1|² - |g2|²) u = -(z1² - z2²). 둘을 최소제곱으로.
    a = np.array([g[0] @ g[1], g[0] @ g[0] - g[1] @ g[1]])
    b = np.array([-z[0] * z[1], -(z[0] ** 2 - z[1] ** 2)])
    if a @ a < 1e-24:
        return None
    u = float(a @ b / (a @ a))
    if not np.isfinite(u) or u <= 0:
        return None
    f2 = 1.0 / u
    f = np.sqrt(f2)
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    A = np.linalg.inv(K) @ H
    lam = 2.0 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    if (lam * A[:, 2])[2] < 0:  # 코트가 카메라 앞(+z)에 있게
        lam = -lam
    r1, r2, t = lam * A[:, 0], lam * A[:, 1], lam * A[:, 2]
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    c = -R.T @ t
    return Camera(K, R, t, up=1.0 if c[2] >= 0 else -1.0)


def rim_point(cam: Camera, spec, side: str) -> np.ndarray:
    """림 가운데 (높이 3.05m) 의 화면 자리."""
    rx = spec.rim_from_baseline if side == "left" else spec.length - spec.rim_from_baseline
    return cam.project([[rx, spec.width / 2.0, RIM_HEIGHT]])[0]
