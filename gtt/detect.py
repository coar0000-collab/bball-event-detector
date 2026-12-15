"""사람·공 검출 (YOLOX ONNX, OpenCV DNN 으로 돌림 — torch·GPU 없이 CPU 로).

YOLOX(Megvii, Apache-2.0)의 COCO 모델 ONNX 를 cv2.dnn 으로 읽는다. 사람(class 0)·공(sports ball, class 32)만 쓴다.
슛 화면에서 공을 든 사람(슈터)을 골라 발 자리(박스 아래 가운데)를 찍는 데 쓴다 (auto-foot).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PERSON, BALL = 0, 32


@dataclass
class Det:
    cls: int
    score: float
    box: tuple[float, float, float, float]  # 원본 화면 x0, y0, x1, y1

    @property
    def foot(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2.0, y1

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def preprocess(img: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """YOLOX 입력: 비율 유지로 줄여 왼쪽 위에 붙이고 나머지는 114, BGR 0~255 그대로, (1, 3, size, size) float32."""
    r = min(size / img.shape[0], size / img.shape[1])
    pad = np.full((size, size, 3), 114, np.uint8)
    rs = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)), interpolation=cv2.INTER_LINEAR)
    pad[: rs.shape[0], : rs.shape[1]] = rs
    return np.ascontiguousarray(pad.transpose(2, 0, 1)[None], dtype=np.float32), r


def decode(out: np.ndarray, size: int, ratio: float, conf: float = 0.3, nms: float = 0.45,
           classes=(PERSON, BALL), class_conf: dict | None = None) -> list[Det]:
    """YOLOX 출력 (1, N, 5+80) → 원본 화면 Det. 격자·stride 로 풀고(8/16/32), 점수 = 물체 × 클래스, 클래스마다 NMS."""
    o = np.array(out, np.float32).reshape(-1, out.shape[-1])
    grids, strides = [], []
    for s in (8, 16, 32):
        n = size // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    g, st = np.concatenate(grids), np.concatenate(strides)
    if len(g) != len(o):
        raise ValueError(f"YOLOX 출력 {len(o)}개가 입력 {size} 격자 {len(g)}개와 다릅니다 (모델 입력 크기 확인)")
    xy = (o[:, :2] + g) * st
    wh = np.exp(o[:, 2:4]) * st
    boxes = np.c_[xy - wh / 2, xy + wh / 2] / ratio
    res = []
    for c in classes:
        thr = (class_conf or {}).get(c, conf)
        sc = o[:, 4] * o[:, 5 + c]
        keep = np.flatnonzero(sc >= thr)
        if not len(keep):
            continue
        b = boxes[keep]
        idx = cv2.dnn.NMSBoxes([[float(x0), float(y0), float(x1 - x0), float(y1 - y0)] for x0, y0, x1, y1 in b],
                               sc[keep].tolist(), thr, nms)
        for i in np.array(idx).reshape(-1):
            res.append(Det(c, float(sc[keep[i]]), tuple(float(v) for v in b[i])))
    return res


class Detector:
    def __init__(self, onnx_path: str, size: int = 640):
        self.net = cv2.dnn.readNetFromONNX(onnx_path)
        self.size = size

    def __call__(self, img: np.ndarray, conf: float = 0.3, ball_conf: float = 0.1) -> list[Det]:
        x, r = preprocess(img, self.size)
        self.net.setInput(x)
        out = self.net.forward()
        return decode(out, self.size, r, conf=conf, class_conf={BALL: ball_conf})


def pick_shooter(dets: list[Det], ignore=None, reach: float = 0.35) -> tuple[Det | None, Det | None, str]:
    """슛 화면 검출 → (슈터, 공, 이유). 공 가운데가 사람 박스(위로 키의 reach 배 늘림, 슛 동작은 공이 머리 위) 안이면 그 사람,
    여럿이면 공과 박스 가로 가운데가 가까운 사람. 공을 못 찾거나 아무 박스에도 안 들면 None (짐작하지 않는다).
    ignore(방송 그래픽 자리 bool 화면)에 발이 걸친 사람은 뺀다."""
    people = [d for d in dets if d.cls == PERSON]
    if ignore is not None:
        h, w = ignore.shape[:2]
        people = [d for d in people if not ignore[min(h - 1, max(0, int(d.foot[1]))), min(w - 1, max(0, int(d.foot[0])))]]
    balls = sorted((d for d in dets if d.cls == BALL), key=lambda d: -d.score)
    if not people:
        return None, balls[0] if balls else None, "no_person"
    if not balls:
        return None, None, "no_ball"
    for ball in balls:
        bx, by = ball.center
        hold = []
        for p in people:
            x0, y0, x1, y1 = p.box
            hgt = y1 - y0
            if x0 - 0.1 * hgt <= bx <= x1 + 0.1 * hgt and y0 - reach * hgt <= by <= y1:
                hold.append(p)
        if hold:
            return min(hold, key=lambda p: abs(p.center[0] - bx)), ball, "ball_in_box"
    return None, balls[0], "ball_free"


def ball_like(frame: np.ndarray, d: Det, hue=(0, 28), min_sat: int = 60, min_val: int = 40, red_wrap: int = 172) -> bool:
    """공 박스 가운데(60%)의 색이 농구공(주황·갈색)인지: HSV 중앙값 색상 hue 범위(또는 red_wrap 이상 — 붉은 쪽이 180 에서
    0 으로 넘어감), 채도·밝기 하한. 실제 KBA: 공으로 잡힌 것 29개 중 신발 10(형광·빨강·흰색)·로고 4 였고,
    점수 0.3 넘는 진짜 공 33개 중 5개가 색상 0~3 이었다(그래서 하한 0)."""
    x0, y0, x1, y1 = d.box
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, 0.3 * (x1 - x0), 0.3 * (y1 - y0)
    h, w = frame.shape[:2]
    a0, a1 = int(max(0, cx - hw)), int(min(w, cx + hw + 1))
    b0, b1 = int(max(0, cy - hh)), int(min(h, cy + hh + 1))
    if a1 <= a0 or b1 <= b0:
        return False
    hsv = cv2.cvtColor(frame[b0:b1, a0:a1], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    mh, ms, mv = np.median(hsv, axis=0)
    return bool((hue[0] <= mh <= hue[1] or mh >= red_wrap) and ms >= min_sat and mv >= min_val)


def detect_in(det, frame: np.ndarray, rect=None, conf: float = 0.3, ball_conf: float = 0.1) -> list[Det]:
    """frame 의 rect (x0, y0, w, h) 부분만 원본 해상도로 검출해 원본 화면 좌표로. 모델 입력(640)보다 큰 화면을 통째로 넣으면
    줄어들어 공이 5px 남짓이 된다(실제 KBA 1280x720 → 640: 공을 거의 못 잡음). rect None 이면 화면 전체."""
    if rect is None:
        return det(frame, conf=conf, ball_conf=ball_conf)
    x0, y0, w, h = (int(v) for v in rect)
    out = []
    for d in det(frame[y0:y0 + h, x0:x0 + w], conf=conf, ball_conf=ball_conf):
        b = d.box
        out.append(Det(d.cls, d.score, (b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0)))
    return out


def ball_candidates(dets: list[Det], frame: np.ndarray | None = None, ignore=None, shoe: float = 0.7,
                    color: bool = True) -> list[Det]:
    """공 검출 중 공일 법한 것: 방송 그래픽 자리(ignore) 밖, 사람 박스 아래쪽(키의 shoe 배 아래, 신발) 아님, 색이 농구공."""
    people = [d for d in dets if d.cls == PERSON]
    out = []
    for b in (d for d in dets if d.cls == BALL):
        bx, by = b.center
        if ignore is not None:
            h, w = ignore.shape[:2]
            if ignore[min(h - 1, max(0, int(by))), min(w - 1, max(0, int(bx)))]:
                continue
        if any(p.box[0] <= bx <= p.box[2] and p.box[1] + shoe * (p.box[3] - p.box[1]) <= by <= p.box[3] + 5 for p in people):
            continue
        if color and frame is not None and not ball_like(frame, b):
            continue
        out.append(b)
    return out


def pass_time(cx, cy, pt, t0: float, t1: float, n: int = 200) -> tuple[float, float]:
    """공 길이 t0~t1 사이에서 화면 점 pt(림 등)에 가장 가까이 가는 (시각, 거리 px)."""
    tt = np.linspace(t0, t1, n)
    d = np.hypot(np.polyval(cx, tt) - pt[0], np.polyval(cy, tt) - pt[1])
    i = int(np.argmin(d))
    return float(tt[i]), float(d[i])


def flight_fit(pts, tol: float = 10.0, min_pts: int = 4, acc=(20.0, 3000.0), tries: int = 400, seed: int = 0,
               through=None, through_tol: float = 20.0, after: float = 0.5):
    """공 후보 (t, x, y) 들(같은 화면 좌표로 옮긴 것)에서 날아가는 공의 길: x, y 를 t 의 2차식으로(원근·카메라 기울기 포함),
    y 가속(화면 아래로 +)이 acc 범위. 세 점씩 골라(RANSAC) tol px 안에 드는 서로 다른 시각이 가장 많은 것.
    through(화면 점들, 예: 림) 를 주면 길이 마지막 점 뒤 after 초 안에 그중 하나를 through_tol px 안으로 지나는 것만 —
    들어간 슛의 공은 림을 지난다(패스·튄 공·우연히 맞은 가짜 길 거르기).
    반환 (x 계수, y 계수, 쓴 점 번호) — 계수는 np.polyfit 순서(t², t, 1) — 또는 None."""

    def passes(cx, cy, inl):
        if through is None:
            return True
        t0, t1 = P[inl, 0].min() - 0.1, P[inl, 0].max() + after
        return any(pass_time(cx, cy, q, t0, t1)[1] <= through_tol for q in through)

    P = np.asarray(pts, float).reshape(-1, 3)
    P[:, 0] = np.round(P[:, 0], 3)  # 0.1*3 과 0.3 같은 시각 (polyfit 이 같은 t 를 다르다고 보면 불안정)
    if len(P) < min_pts or len(np.unique(P[:, 0])) < min_pts:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(tries):
        idx = rng.choice(len(P), 3, replace=False)
        if len(np.unique(P[idx, 0])) < 3:
            continue
        cx = np.polyfit(P[idx, 0], P[idx, 1], 2)
        cy = np.polyfit(P[idx, 0], P[idx, 2], 2)
        if not acc[0] <= cy[0] <= acc[1]:
            continue
        r = np.hypot(np.polyval(cx, P[:, 0]) - P[:, 1], np.polyval(cy, P[:, 0]) - P[:, 2])
        inl = np.flatnonzero(r <= tol)
        nt = len(np.unique(P[inl, 0]))
        if nt >= min_pts and passes(cx, cy, inl) and (best is None or nt > best[0] or (nt == best[0] and r[inl].sum() < best[1])):
            best = (nt, r[inl].sum(), inl)
    if best is None:
        return None
    inl = best[2]
    cx = np.polyfit(P[inl, 0], P[inl, 1], 2)
    cy = np.polyfit(P[inl, 0], P[inl, 2], 2)
    if not acc[0] <= cy[0] <= acc[1] or not passes(cx, cy, inl):
        return None
    return cx, cy, inl


def release_shooter(people: list[Det], cx, cy, t_first: float, back: float = 0.8, step: float = 1 / 30,
                    head: float = 0.35, gap: float = 0.2) -> tuple[Det | None, float | None]:
    """날아가는 공의 길을 처음 잡힌 시각 t_first 에서 거꾸로(back 초까지) 따라가며 사람 박스의 손 자리(머리 위 키의 head 배부터
    박스 가운데까지 — 공이 손을 떠나는 자리)에 드는지 본다. 처음 든 뒤 gap 초 넘게 아무 자리에도 안 들면 멈추고, 그때까지
    가장 앞(이른 시각)에 든 사람 = 슈터. 슈터 앞에서 손을 뻗은 수비가 먼저 걸려도 공은 그 뒤 슈터 손에서 나왔으므로.
    (슈터, 그 사람 자리에 처음 들어선 시각 = 공이 손을 떠난 시각 짐작) 또는 (None, None)."""
    tau = t_first
    best, best_tau, last_hit = None, None, None
    while tau >= t_first - back - 1e-9:
        x, y = float(np.polyval(cx, tau)), float(np.polyval(cy, tau))
        hit = []
        for p in people:
            x0, y0, x1, y1 = p.box
            hh = y1 - y0
            if x0 - 0.1 * hh <= x <= x1 + 0.1 * hh and y0 - head * hh <= y <= y0 + 0.5 * hh:
                hit.append(p)
        if hit:
            p = min(hit, key=lambda q: abs(q.center[0] - x))
            if p is not best:
                best, best_tau = p, tau
            last_hit = tau
        elif last_hit is not None and last_hit - tau > gap:
            break
        tau -= step
    return (best, best_tau) if best is not None else (None, None)


def ray_candidates(people: list[Det], feet_xy, end, w, T: float, t_lo: float, perp: float = 1.0, z_range=(1.3, 3.6),
                   z_target: float = 2.2) -> list[dict]:
    """3D 공 길(camera.ballistic_fit: 시각 T 에 림 end 를 속도 w 로 지남)의 바닥 자취는 림에서 슈터 쪽으로 곧은 선이다.
    발(코트 m, feet_xy)이 그 선에서 perp m 안이고, 그 자리 위 공 높이가 z_range 안이며, 림보다 먼저(t_lo 이후) 지나는
    사람마다 점수 = (선에서 거리/0.5m)² + ((공 높이 − z_target)/0.4m)² (작을수록 슈터). 공은 발보다 조금 앞·위에서 떠나므로
    발 위 공 높이는 2.2m 쯤. 화면에서는 겹쳐 보이는 앞의 수비(공이 그 위로 3m 넘게 지나감)·뒤의 사람(공이 너무 낮음)을
    높이로 가른다 (합성: 수비가 0.9m 앞에 있어도 관측이 공 길 앞부분부터 있으면 40개 중 36개)."""
    end = np.asarray(end, float)
    vxy = np.asarray(w[:2], float)
    s2 = float(vxy @ vxy)
    if s2 < 1e-6:
        return []
    out = []
    for i, (p, f) in enumerate(zip(people, feet_xy)):
        if f is None:
            continue
        r = np.asarray(f, float) - end[:2]
        dt = float(r @ vxy) / s2
        dperp = abs(r[0] * vxy[1] - r[1] * vxy[0]) / np.sqrt(s2)
        z = end[2] + w[2] * dt - 0.5 * 9.81 * dt * dt
        if dt <= 0 and T + dt >= t_lo and dperp <= perp and z_range[0] <= z <= z_range[1]:
            out.append({"i": i, "det": p, "t": T + dt, "z": z, "perp": dperp, "dist": float(np.hypot(*r)),
                        "score": (dperp / 0.5) ** 2 + ((z - z_target) / 0.4) ** 2})
    return sorted(out, key=lambda c: c["score"])


def release_shooter_3d(people: list[Det], feet_xy, end, w, T: float, t_lo: float, **kw) -> tuple[Det | None, float | None, dict]:
    """ray_candidates 중 점수가 가장 좋은 사람 = 슈터. (슈터, 그 자리를 지난 시각, 진단) 또는 (None, None, {})."""
    c = ray_candidates(people, feet_xy, end, w, T, t_lo, **kw)
    if not c:
        return None, None, {}
    b = c[0]
    return b["det"], b["t"], {"auto_ball_z_m": round(b["z"], 2), "auto_ray_perp_m": round(b["perp"], 2),
                              "auto_rim_dist_m": round(b["dist"], 2), "auto_ray_cands": len(c)}


def torso_lab(frame: np.ndarray, d: Det) -> tuple[float, float, float] | None:
    """사람 박스 가슴 자리(가로 30~70%, 세로 20~45%)의 Lab 중앙값 — 유니폼 색으로 팀 가르기."""
    x0, y0, x1, y1 = d.box
    w, h = x1 - x0, y1 - y0
    H, W = frame.shape[:2]
    a0, a1 = int(max(0, x0 + 0.3 * w)), int(min(W, x0 + 0.7 * w))
    b0, b1 = int(max(0, y0 + 0.2 * h)), int(min(H, y0 + 0.45 * h))
    if a1 - a0 < 2 or b1 - b0 < 2:
        return None
    lab = cv2.cvtColor(frame[b0:b1, a0:a1], cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return tuple(float(v) for v in np.median(lab, axis=0))


def team_clusters(feats, k: int = 2, seed: int = 0):
    """유니폼 색(Lab) 들을 k 묶음으로 (k-means). 반환 (묶음 번호 배열, 가운데들)."""
    X = np.asarray(feats, np.float32).reshape(-1, 3)
    if len(X) < k:
        return np.zeros(len(X), int), X
    cv2.setRNGSeed(seed)
    _, lab, cen = cv2.kmeans(X, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1), 5,
                             cv2.KMEANS_PP_CENTERS)
    return lab.reshape(-1), cen


def motion_balls(frame: np.ndarray, prev_gray: np.ndarray, rect=None, r_range=(2.0, 14.0), min_diff: int = 25,
                 hue_max: int = 28, red_wrap: int = 172, min_sat: int = 90, min_val: int = 60, min_fill: float = 0.45,
                 max_aspect: float = 2.5) -> list[Det]:
    """모델 없이 움직이는 공 찾기: 이웃 화면(prev_gray, 화면 이동을 맞춰 이 화면 좌표로 옮긴 회색)과 밝기 차가 min_diff 넘고
    농구공 색(색상 0~hue_max 또는 red_wrap 이상, 채도·밝기 하한)인 화소 덩어리 중 반지름(넓이로 잰 것)이 r_range 이고
    꽉 찬(원·번진 원) 것. 날아가는 공은 작고(림 근처 KBA 720p 에서 반지름 4~6px) 모델이 자주 놓친다(실제 4판 112 중 40 이
    공 길 못 맞춤). 반환 공 Det(점수 0.05) — 원본 화면 좌표. rect (x0, y0, w, h) 안만 본다."""
    H, W = frame.shape[:2]
    x0, y0, w, h = (0, 0, W, H) if rect is None else (int(v) for v in rect)
    sub = frame[y0:y0 + h, x0:x0 + w]
    g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(g, prev_gray[y0:y0 + h, x0:x0 + w]) > min_diff
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    col = ((hh <= hue_max) | (hh >= red_wrap)) & (ss >= min_sat) & (vv >= min_val)
    m = ((diff & col) * 255).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for x, y, bw, bh, area in st[1:]:
        r = float(np.sqrt(area / np.pi))
        if not r_range[0] <= r <= r_range[1]:
            continue
        if area / float(bw * bh) < min_fill or max(bw, bh) / max(1, min(bw, bh)) > max_aspect:
            continue
        out.append(Det(BALL, 0.05, (float(x + x0), float(y + y0), float(x + x0 + bw), float(y + y0 + bh))))
    return out


def map_det(d: Det, M: np.ndarray) -> Det:
    """박스를 화면 변환 M(3x3)으로 옮긴 Det (네 모서리를 옮긴 뒤 감싸는 박스)."""
    x0, y0, x1, y1 = d.box
    c = np.array([[x0, y0, 1.0], [x1, y0, 1.0], [x0, y1, 1.0], [x1, y1, 1.0]]) @ np.asarray(M, float).T
    c = c[:, :2] / c[:, 2:3]
    return Det(d.cls, d.score, (float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())))
