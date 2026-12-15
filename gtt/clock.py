"""경기 시계가 가는지 멈췄는지: 스코어버그 시계 칸의 화면 변화만 본다 (숫자·점수는 읽지 않는다).

야투는 시계가 가는 중에 들어가고, 자유투는 시계가 멈춘 채 던진다. 그래서 득점 순간 앞뒤의 시계 상태로 점수 차를 보지
않고 자유투를 가를 수 있다 (슛 화면에서 발 자리를 못 찍는 클로즈업 자유투도 포함).
시계 칸이 가는 중이면 1초 사이에 초 자리 숫자가 반드시 바뀌고, 멈추면 그대로다. 스코어버그가 안 보이는 화면(리플레이,
광고, 다른 그래픽)은 시계 칸이 평소 모습(경기 전체 중앙값)과 많이 달라 '?' 로 둔다.
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np


def crop_gray(frame: np.ndarray, roi, ref_size) -> np.ndarray:
    """ref_size(가로, 세로) 기준 [x, y, w, h] 를 이 화면 크기로 옮겨 자른 흑백."""
    x, y, w, h = roi
    fh, fw = frame.shape[:2]
    sx, sy = fw / ref_size[0], fh / ref_size[1]
    x0, y0 = int(round(x * sx)), int(round(y * sy))
    x1, y1 = int(round((x + w) * sx)), int(round((y + h) * sy))
    return cv2.cvtColor(frame[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2GRAY)


def states(ts, crops, gap_n: int = 2, diff_thr: int = 40, change_frac: float = 0.01, present_tol: int = 30,
           present_min: float = 0.6, bright: int = 160, ink_min: float = 0.03, ink_max: float = 0.6) -> list[dict]:
    """같은 크기 흑백 자르기들(시각 순) → 시각마다 {t_sec, change, present, ink, state}. state: R(감) / S(멈춤) / ?(안 보임).
    gap_n 칸 앞 자르기와 diff_thr 넘게 달라진 화소 비율이 change_frac 이상이면 R. 시계가 보이는 화면만 잰다:
    평소 모습(중앙값)에서 present_tol 안인 화소가 present_min 이상이고, 흰 숫자(밝기 bright 이상) 화소가 ink_min~ink_max.
    흰 숫자 조건이 없으면 어두운 화면·로고 전환을 '시계 있음'으로 보고 그 변화를 감(R)으로 잘못 본다
    (실제 KBA D201 346.5·D202 3803.5: 멈춘 시계 사이에 가짜 R 이 끼어 자유투를 야투로, 무작위로 뽑은 R 의 3~6%)."""
    stack = np.stack(crops).astype(np.int16)
    sub = stack[:: max(1, len(stack) // 400)]
    med = np.median(sub, axis=0)
    present = (np.abs(stack - med) <= present_tol).mean(axis=(1, 2))
    ink = (stack >= bright).mean(axis=(1, 2))
    seen = (present >= present_min) & (ink >= ink_min) & (ink <= ink_max)
    rows = []
    for i, t in enumerate(ts):
        if i >= gap_n and seen[i] and seen[i - gap_n]:
            ch = float((np.abs(stack[i] - stack[i - gap_n]) > diff_thr).mean())
            st = "R" if ch >= change_frac else "S"
        else:
            ch, st = float("nan"), "?"
        rows.append({"t_sec": round(float(t), 2), "change": round(ch, 4) if ch == ch else "", "present": round(float(present[i]), 3),
                     "ink": round(float(ink[i]), 3), "state": st})
    return rows


def track(video, roi, ref_size, step: float = 0.5, gap: float = 1.0, start: float = 0.0, end: float | None = None,
          **kw) -> list[dict]:
    """영상 전체(또는 start~end)를 step 초마다 보고 시계 상태 (states 참고). gap 초 앞 화면과 비교한다."""
    ts, crops = [], []
    for t, f in video.iterate(step=step, start=start, end=end):
        ts.append(t)
        crops.append(crop_gray(f, roi, ref_size))
    if not crops:
        return []
    return states(ts, crops, gap_n=max(1, int(round(gap / step))), **kw)


def load(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """clock-track CSV → (시각들, 상태 문자 배열)."""
    with open(path, encoding="utf-8-sig") as f:  # clock-track 은 엑셀용 BOM 을 붙여 쓴다
        rows = list(csv.DictReader(f))
    return np.array([float(r["t_sec"]) for r in rows]), np.array([r["state"] for r in rows])


def state_at(ts: np.ndarray, st: np.ndarray, t: float, tol: float = 0.6) -> str:
    """t 에 가장 가까운 기록의 상태 (tol 초 안에 없으면 '?')."""
    if not len(ts):
        return "?"
    i = int(np.argmin(np.abs(ts - t)))
    return str(st[i]) if abs(ts[i] - t) <= tol else "?"


def seq(ts: np.ndarray, st: np.ndarray, t: float, before: int = 30, after: int = 5) -> str:
    """t-before ~ t+after 초를 1초 칸마다 한 글자로 (R/S/?). 칸 안에 R 이 하나라도 있으면 R, 모두 S 면 S."""
    out = []
    for d in range(-before, after + 1):
        m = (ts >= t + d - 0.5) & (ts < t + d + 0.5)
        s = st[m]
        out.append("?" if not len(s) or (s == "?").all() else "R" if (s == "R").any() else "S")
    return "".join(out)


def ft_features(ts: np.ndarray, st: np.ndarray, t_event: float, min_lag: float = 3.0, max_lag: float = 20.0,
                hold: float = 4.0) -> dict:
    """득점(점수판이 바뀐 시각 t_event) 하나의 시계 단서. 실제 득점은 점수판보다 min_lag~max_lag 초 먼저다.
    - stop_hold: t_event-min_lag 앞 hold 초가 모두 멈춤(S) 이면 True — 들어갈 수 있는 가장 늦은 순간 앞에도 시계가 멈춰 있었다.
    - run_frac: t_event-max_lag ~ t_event-min_lag 중 시계가 간 비율 (? 빼고).
    - stop_run_s: t_event-min_lag 를 포함하는 멈춤 구간이 그 앞으로 몇 초 이어졌는지 (0 = 그때 가는 중).
    - seq: t_event-30 ~ t_event+5 를 1초씩 (seq 참고)."""
    t_hi, t_lo = t_event - min_lag, t_event - max_lag
    m = (ts >= t_lo) & (ts <= t_hi) & (st != "?")
    run_frac = float((st[m] == "R").mean()) if m.any() else float("nan")
    h = (ts >= t_hi - hold) & (ts <= t_hi)
    known = h & (st != "?")
    stop_hold = bool(known.sum() >= max(2, 0.5 * h.sum()) and (st[known] == "S").all())
    run = 0.0
    if state_at(ts, st, t_hi) == "S":
        prev = ts[(ts <= t_hi) & (st == "R")]
        run = float(t_hi - prev.max()) if len(prev) else float(t_hi - ts.min())
    return {"clock_stop_hold": stop_hold, "clock_run_frac": "" if run_frac != run_frac else round(run_frac, 2),
            "clock_stop_run_s": round(run, 1), "clock_seq": seq(ts, st, t_event)}


def made_moment(ts_g: np.ndarray, st_g: np.ndarray, ts_s: np.ndarray, st_s: np.ndarray, t_event: float,
                min_lag: float = 2.0, max_lag: float = 25.0, gap: float = 1.0, hold: float = 1.0,
                both_stop: bool = False, used=()) -> dict:
    """야투 득점(점수판이 바뀐 시각 t_event) 의 들어간 순간 짐작: 샷클록 칸이 가다가(R) 멈춘(S) 때.
    공이 들어가면 샷클록을 24 로 되돌리고 스로인을 코트 안 선수가 만질 때까지 세워 둔다. 경기 시계는 (4쿼터 마지막 2분 말고는)
    계속 가므로 '경기 시계 R, 샷클록 R→S' 가 들어간 순간의 표시다(파울·바이얼레이션은 경기 시계도 멈춤). 점수판은 실제 득점보다
    2.9~24.6초 늦게 바뀐다(실제 KBA D201·D202, 림 통과 기준) — 그래서 t_event-max_lag ~ t_event-min_lag 에서 가장 늦은 것.
    상태는 gap 초 앞 화면과 비교한 것이라 처음 S 가 보인 때보다 gap 초쯤 앞이 멈춘 순간이다.
    멈춤이 hold 초 넘게 이어진 것만 (되돌린 뒤 스로인까지 3~5초 섬; 0.5초짜리 가짜 멈춤 빼기 — 실제 KBA D201 181.0 등).
    멈춤 길이는 창으로 자르지 않은 전체 기록에서 잰다 (창 끝에 걸린 멈춤이 한 칸만 남아 빠지던 것 — D201 3255.9 등).
    used: 앞 득점이 이미 쓴 멈춘 순간들 — 0.5초 안이면 건너뛴다 (같은 멈춤을 두 득점이 고름 — D201 4259.5 가 9초 앞
    4247.0 의 멈춤을 골랐다).
    both_stop: 경기 시계도 멈춘 것을 경기 시계가 간 것이 없을 때만 대신 쓸지 (4쿼터 마지막 2분; 파울과 헷갈려 기본 끔).
    반환 {made_t, made_how(game_run / both_stop / none), made_lag(t_event-made_t)}."""
    lo, hi = t_event - max_lag, t_event - min_lag
    step = float(np.median(np.diff(ts_s))) if len(ts_s) > 1 else 0.5
    idx = np.flatnonzero((ts_s >= lo - gap) & (ts_s <= hi + gap))
    found = []
    for i in idx:
        if i < 1 or not (st_s[i] == "S" and st_s[i - 1] == "R"):
            continue
        tm = float(ts_s[i] - gap)
        if not lo <= tm <= hi or any(abs(tm - u) <= 0.5 for u in used):
            continue
        j = i
        while j + 1 < len(ts_s) and st_s[j + 1] == "S":
            j += 1
        if ts_s[j] - ts_s[i] + step + 1e-9 < hold:  # 멈춤이 짧다 — 가짜 멈춤 (칸 하나 = step 초)
            continue
        g = state_at(ts_g, st_g, float(ts_s[i]))
        found.append((tm, "game_run" if g == "R" else "both_stop"))
    run = [f for f in found if f[1] == "game_run"]
    pick = run[-1] if run else (found[-1] if found and both_stop else None)
    if pick is None:
        return {"made_t": "", "made_how": "none", "made_lag": ""}
    return {"made_t": round(pick[0], 2), "made_how": pick[1], "made_lag": round(t_event - pick[0], 2)}
