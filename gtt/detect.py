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
