"""명령줄 도구. `gtt <명령> --help` 로 옵션을 볼 수 있다.

화면 창이 뜨는 명령(scorebug-setup, scorebug-learn, calibrate, click-shots)은
opencv-python(GUI 포함) 이 설치된 데스크톱에서 실행해야 한다.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import court as C
from . import homography as HG
from . import scorebug as SB
from .video import Video, fmt_time

WIN_MAX_W = 1600


# ---------------------------------------------------------------- 공용
def _fit_window(img: np.ndarray) -> tuple[np.ndarray, float]:
    s = min(1.0, WIN_MAX_W / img.shape[1])
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, s


def _spec(name: str) -> C.CourtSpec:
    """FIBA·NBA 또는 체육관별 규격 JSON 경로 ({"base": "FIBA", "name": "...", "three_radius": 6.75, ...}).
    "hidden": [[x0, y0, x1, y1], ...] 은 중계 카메라에서 늘 안 보이는 코트 자리 (gtt hidden-lines).
    아마추어 체육관은 3점 라인이 옛 규격(6.25m)으로 남아 있거나 두 줄로 칠해진 곳이 있어, 경기에 쓰는 실제 칠한 라인에 맞춘다."""
    if name.upper() in C.SPECS:
        return C.SPECS[name.upper()]
    p = Path(name)
    if not p.exists():
        sys.exit(f"코트 규격 '{name}' 을 모릅니다 (FIBA, NBA 또는 규격 JSON 경로)")
    d = json.loads(p.read_text(encoding="utf-8"))
    base = C.SPECS[str(d.pop("base", "FIBA")).upper()]
    fields = {f.name for f in dataclasses.fields(C.CourtSpec)}
    bad = sorted(set(d) - fields)
    if bad:
        sys.exit(f"{name}: 모르는 항목 {bad} (쓸 수 있는 것: {sorted(fields)})")
    d.setdefault("name", p.stem)
    skip = tuple(str(x) for x in d.pop("skip", []) or [])
    hidden = tuple(tuple(float(x) for x in r) for r in d.pop("hidden", []) or [])
    if any(len(r) != 4 for r in hidden):
        sys.exit(f"{name}: hidden 은 [x0, y0, x1, y1] 목록이어야 합니다")
    return dataclasses.replace(base, hidden=hidden, skip=skip,
                               **{k: (v if k == "name" else float(v)) for k, v in d.items()})


def _write_csv(path: str, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: 엑셀에서 한글 안 깨짐
        if not rows:
            f.write("")
            return
        keys = list(dict.fromkeys(k for r in rows for k in r))  # 예전 CSV 에 없던 열도 받기
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def _put(img, text, org, scale=0.7, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------- grab
def cmd_grab(a):
    v = Video(a.video)
    frame = v.frame_at(a.t)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, frame)
    print(f"저장: {a.out} ({v.width}x{v.height}, {fmt_time(a.t)})")


# ---------------------------------------------------------------- scorebug
def cmd_scorebug_setup(a):
    v = Video(a.video)
    frame = v.frame_at(a.t)
    shown, s = _fit_window(frame)
    rois = {}
    for key in ["home", "away"] + (["clock", "period"] if a.with_clock else []):
        print(f"[{key}] 점수 숫자만 꼭 맞게 드래그한 뒤 Enter (취소 c). 팀 이름·로고는 빼세요.")
        r = cv2.selectROI(f"select {key} score", shown, showCrosshair=False)
        cv2.destroyAllWindows()
        if r[2] == 0 or r[3] == 0:
            print(f"{key} 건너뜀")
            continue
        rois[key] = [int(round(x / s)) for x in r]
    if "home" not in rois or "away" not in rois:
        sys.exit("home, away 영역은 꼭 필요합니다.")
    cfg = SB.ScorebugConfig(rois=rois, reference_size=(v.width, v.height), home_name=a.home, away_name=a.away)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cfg.save(a.out)
    print(f"저장: {a.out}")


def cmd_scorebug_learn(a):
    v = Video(a.video)
    cfg = SB.ScorebugConfig.load(a.config)
    tmpl = SB.DigitTemplates.load(a.templates) if Path(a.templates).exists() else SB.DigitTemplates()
    times = [float(t) for t in a.times.split(",")] if a.times else list(
        np.linspace(60, max(120, v.duration - 60), a.n))
    for t in times:
        frame = v.frame_at(t)
        crops = [cfg.crop(frame, "home"), cfg.crop(frame, "away")]
        preview = np.hstack([cv2.resize(c, (int(c.shape[1] * 120 / max(1, c.shape[0])), 120)) for c in crops])
        cv2.imshow("scorebug (home | away) - type values in console", preview)
        cv2.waitKey(300)
        ans = input(f"{fmt_time(t)}  홈 점수 원정 점수 (예: 47 52, 안 보이면 Enter): ").split()
        if len(ans) != 2:
            continue
        for crop, val in zip(crops, ans):
            if not SB.learn(tmpl, crop, val):
                print(f"  '{val}' 글자 수와 잘린 글자 수가 달라 건너뜀 (ROI 를 다시 잡아야 할 수도 있음)")
    cv2.destroyAllWindows()
    tmpl.save(a.templates)
    miss = tmpl.missing()
    print(f"저장: {a.templates}" + (f"  아직 없는 숫자: {' '.join(miss)} → 다른 시각으로 한 번 더 실행하세요" if miss else "  0~9 모두 등록됨"))


def cmd_scorebug_read(a):
    v = Video(a.video)
    cfg = SB.ScorebugConfig.load(a.config)
    if a.templates and Path(a.templates).exists():
        tmpl = SB.DigitTemplates.load(a.templates)
        if tmpl.missing():
            print(f"경고: 실제 화면에서 등록하지 않은 숫자 {tmpl.missing()} → 글꼴 대체 템플릿으로 보충합니다. "
                  f"중계 글꼴과 달라 잘못 읽을 수 있으니, 그 숫자가 나오는 화면에서 scorebug-learn 으로 등록하세요.")
            fb = SB.DigitTemplates.from_fonts()
            for d in tmpl.missing():
                for g in fb.samples.get(d, []):
                    tmpl.add(d, g)
    else:
        print("경고: 템플릿이 없어 기본 글꼴 템플릿을 씁니다. scorebug-learn 으로 등록하면 훨씬 정확합니다.")
        tmpl = SB.DigitTemplates.from_fonts()
    det = SB.ScoreChangeDetector(stable_n=a.stable_n)
    events, raw = [], []
    last_print = 0.0
    for t, frame in v.iterate(step=a.step, start=a.start, end=a.end):
        # 확정된 점수를 알면 그 근처 값으로만 읽는다 (한 번에 +4 이상 바뀌는 판독은 잘못 읽은 것)
        ph, pa = det.state if det.state is not None else (None, None)
        rh = SB.read_number_near(cfg.crop(frame, "home"), tmpl, ph, cfg.max_digits)
        ra = SB.read_number_near(cfg.crop(frame, "away"), tmpl, pa, cfg.max_digits)
        raw.append({"t_sec": round(t, 2), "home": rh.value, "away": ra.value, "home_conf": round(rh.confidence, 3), "away_conf": round(ra.confidence, 3)})
        # 판독 신뢰도가 낮은 화면(쿼터 사이 다른 그래픽 등)은 버린다 (실제 KBA D201 1171.0: 7-7 을 0.26/0.16 으로 읽어 가짜 득점 2개)
        hv = rh.value if rh.confidence >= a.min_conf else None
        av = ra.value if ra.confidence >= a.min_conf else None
        for e in det.push(t, hv, av):
            row = e.as_row()
            row["team_name"] = cfg.home_name if e.team == "home" else cfg.away_name
            row["time"] = fmt_time(e.t)
            events.append(row)
            print(f"{row['time']}  {row['team_name']} +{e.delta}  ({e.home}:{e.away}) {e.flag}")
        if t - last_print > 300:
            last_print = t
            print(f"... {fmt_time(t)} 처리 중", file=sys.stderr)
    from .scorecheck import resolve_corrections

    before = [(e["flag"], e["delta"]) for e in events]
    events = resolve_corrections(events)
    # 읽는 동안 찍은 줄은 정정 정리 전이라, 정리로 바뀐 변화는 따로 알려 준다
    for (f0, d0), e in zip(before, events):
        if (f0, d0) != (e["flag"], e["delta"]):
            note = {"revert": "잠깐 내렸다 되돌림 → 득점 아님", "reverted": "뒤에 지움 → 득점 아님",
                    "merged": "앞 득점을 고친 것"}.get(e["flag"], e.get("note", ""))
            print(f"정정 정리: {e['time']}  {e['team_name']} {d0:+d} {f0} → {int(e['delta']):+d} {e['flag']} ({note})")
    _write_csv(a.out, events)
    if a.raw:
        _write_csv(a.raw, raw)
    ok = sum(1 for e in events if e["flag"] == "ok")
    print(f"저장: {a.out}  (점수 변화 {len(events)}건, 정상 {ok}건, 확인 필요 {len(events) - ok}건)")


# ---------------------------------------------------------------- 경기 시계 (자유투 단서)
def _clock_roi(a):
    if a.roi:
        roi = [int(float(x)) for x in a.roi.split(",")]
        ref = tuple(int(x) for x in a.ref_size.lower().split("x"))
        return roi, ref
    cfg = SB.ScorebugConfig.load(a.config)
    if "clock" not in cfg.rois:
        raise SystemExit(f"{a.config} 에 rois.clock(경기 시계 칸 [x, y, w, h])이 없습니다. --roi 로 주세요.")
    return cfg.rois["clock"], cfg.reference_size


def cmd_clock_track(a):
    """스코어버그 경기 시계 칸이 1초 사이에 바뀌는지(감/멈춤)를 영상 전체에서 기록한다. 숫자·점수는 읽지 않는다."""
    from . import clock as CK

    roi, ref = _clock_roi(a)
    rows = CK.track(Video(a.video), roi, ref, step=a.step, gap=a.gap, start=a.start, end=a.end, change_frac=a.change_frac,
                    ink_min=a.ink_min, ink_max=a.ink_max)
    _write_csv(a.out, rows)
    n = len(rows)
    cnt = {k: sum(1 for r in rows if r["state"] == k) for k in "RS?"}
    ch = np.array([r["change"] for r in rows if r["change"] != ""], float)
    print(f"저장: {a.out} ({n}개, 감 {cnt['R']} / 멈춤 {cnt['S']} / 안 보임 {cnt['?']})")
    if len(ch):  # 감·멈춤이 두 무리로 갈리는지 (멈춤은 0 근처, 감은 숫자 하나 바뀐 만큼)
        qs = np.percentile(ch, [10, 25, 40, 50, 60, 75, 90])
        print("바뀐 화소 비율 분포 10/25/40/50/60/75/90%: " + " ".join(f"{q:.4f}" for q in qs) + f" (문턱 {a.change_frac})")


def cmd_ft_guess(a):
    """득점마다 경기 시계 단서로 자유투/야투를 가른다 (점수 차는 안 봄).

    점수판이 바뀐 시각(--time-col)보다 min_lag 초 앞(들어갈 수 있는 가장 늦은 순간) 직전 hold 초 동안 시계가 멈춰 있었으면
    자유투(FT). 야투는 들어가는 순간 시계가 가고 있다. --shot-col(사람이 찍은 슛 순간)이 있으면 그 0.5초 앞 시계 상태도
    적는다(단서 자체가 맞는지 보는 용도). CSV 에 zone 열이 있으면(FT 표시) 맞춘 수를 센다."""
    from . import clock as CK
    from . import scorecheck as SC

    ts, st = CK.load(a.clock)
    rows = SC.read_csv(a.events)
    out, conf = [], {}
    for r in rows:
        r2 = dict(r)
        try:
            te = float(r[a.time_col])
        except (KeyError, TypeError, ValueError):
            out.append(r2)
            continue
        f = CK.ft_features(ts, st, te, min_lag=a.min_lag, max_lag=a.max_lag, hold=a.hold)
        r2.update(f)
        r2["ft_guess"] = "FT" if f["clock_stop_hold"] else "FG"
        if a.shot_col and r.get(a.shot_col, "") not in ("", None):
            r2["clock_at_shot"] = CK.state_at(ts, st, float(r[a.shot_col]) - 0.5)
        if "zone" in r:
            lab = "FT" if str(r.get("zone", "")).upper() == "FT" else "FG"
            conf[(lab, r2["ft_guess"])] = conf.get((lab, r2["ft_guess"]), 0) + 1
            r2["ft_label"] = lab
        out.append(r2)
    _write_csv(a.out, out)
    print(f"저장: {a.out} ({len(out)}개)")
    if conf:
        ok = conf.get(("FT", "FT"), 0) + conf.get(("FG", "FG"), 0)
        tot = sum(conf.values())
        print(f"라벨 대비: 맞음 {ok}/{tot} — 자유투 {conf.get(('FT', 'FT'), 0)}/{conf.get(('FT', 'FT'), 0) + conf.get(('FT', 'FG'), 0)}"
              f", 야투 {conf.get(('FG', 'FG'), 0)}/{conf.get(('FG', 'FG'), 0) + conf.get(('FG', 'FT'), 0)}")
        for r in out:
            if r.get("ft_label") and r.get("ft_guess") and r["ft_label"] != r["ft_guess"]:
                print(f"  틀림 {r.get(a.time_col)} {r.get('team', '')}: 라벨 {r['ft_label']} 추정 {r['ft_guess']}  {r['clock_seq']}")


def cmd_shot_moment(a):
    """야투 득점마다 공이 들어간 순간을 샷클록으로 짐작한다 (clock.made_moment, 숫자는 안 읽음): 샷클록 칸 clock-track(--roi 를
    샷클록 칸으로)과 경기 시계 clock-track 에서 '경기 시계 감, 샷클록 감 → 멈춤'. 슛 시각(공이 손을 떠난 때) 짐작 shot_t =
    made_t - --flight-s. 자유투(--ft-col 이 FT)는 건너뛴다. --label-col(사람이 찍은 슛 시각)이 있으면 차이를 낸다."""
    from . import clock as CK
    from . import scorecheck as SC

    tg, sg = CK.load(a.game_clock)
    tsc, ssc = CK.load(a.shot_clock)
    diffs, how = [], {}
    rows = SC.read_csv(a.events)

    def t_of(r):
        try:
            return float(r[a.time_col])
        except (KeyError, TypeError, ValueError):
            return None

    used = []  # (점수판 시각, 쓴 멈춘 순간): 앞 득점이 쓴 멈춤은 다음 득점이 못 씀 (같은 순간 바뀐 득점끼리는 예외)
    out = [dict(r) for r in rows]  # 출력 줄 순서는 입력 그대로, 처리만 시각 순
    for i in sorted(range(len(rows)), key=lambda i: (t_of(rows[i]) is None, t_of(rows[i]) or 0.0)):
        r, r2 = rows[i], out[i]
        te = t_of(r)
        if te is None:
            continue
        if a.ft_col and str(r.get(a.ft_col, "")).upper() == "FT":
            continue
        f = CK.made_moment(tg, sg, tsc, ssc, te, min_lag=a.min_lag, max_lag=a.max_lag, gap=a.gap, hold=a.hold,
                           both_stop=a.both_stop, used=[m for e, m in used if te - e > 1.0])
        if f["made_t"] != "":
            used.append((te, f["made_t"]))
        r2.update(f)
        r2["shot_t"] = "" if f["made_t"] == "" else round(f["made_t"] - a.flight_s, 2)
        how[f["made_how"]] = how.get(f["made_how"], 0) + 1
        if a.label_col and r.get(a.label_col, "") not in ("", None) and f["made_t"] != "":
            d = float(r2["shot_t"]) - float(r[a.label_col])
            r2["shot_t_err"] = round(d, 2)
            diffs.append(d)
    _write_csv(a.out, out)
    msg = f"저장: {a.out} (" + ", ".join(f"{k} {v}" for k, v in sorted(how.items()))
    if diffs:
        d = np.array(diffs)
        msg += (f"; 사람이 찍은 슛 시각과 차이 중앙값 {np.median(d):+.2f}초, |차이| 0.5초 안 {int((abs(d) <= 0.5).sum())}/{len(d)}, "
                f"1초 안 {int((abs(d) <= 1.0).sum())}/{len(d)}, 3초 넘음 {int((abs(d) > 3).sum())}")
    print(msg + ")")


def _gate_row(r, a):
    """한 줄을 문에 걸어 (답할지, 까닭). 필요한 값이 비면 넘김 — 짐작하지 않는다."""
    def num(k):
        for kk in k.split("|"):  # 앞 열이 비면 다음 열
            try:
                return float(r.get(kk, ""))
            except (TypeError, ValueError):
                continue
        return None

    if a.ft_col and str(r.get(a.ft_col, "")).upper() == "FT":
        return True, "ft"
    pts = num("court_points")
    if pts is None:
        return False, "no_points"
    if a.need_why and str(r.get("auto_why", "")) not in a.need_why.split(","):
        return False, f"why_{r.get('auto_why', '') or 'none'}"
    if a.need_team and str(r.get("auto_team_match", "")) not in a.need_team.split(","):
        return False, f"team_{r.get('auto_team_match', '') or 'none'}"
    checks = [("auto_ray_perp_m", a.max_perp, lambda v, x: v <= x, "perp"),
              ("auto_3d_px", a.max_3d_px, lambda v, x: v <= x, "fit3d"),
              ("auto_flight_pts", a.min_flight_pts, lambda v, x: v >= x, "flight_pts"),
              ("ff_votes|h_votes", a.min_votes, lambda v, x: v >= x, "votes"),  # judge-shots 는 ff_votes 에 적음
              ("ff_score", a.min_ff_score, lambda v, x: v >= x, "ff_score"),
              ("made_lag", a.max_made_lag, lambda v, x: v <= x, "lag")]
    for k, x, ok, name in checks:
        if x is None:
            continue
        v = num(k)
        if v is None or not ok(v, x):
            return False, name
    if a.max_z_off is not None:
        z = num("auto_ball_z_m")
        if z is None or abs(z - a.z_ref) > a.max_z_off:
            return False, "ball_z"
    if a.min_margin is not None or a.min_margin3 is not None:
        m = num("margin_m")
        if m is None:
            return False, "no_margin"
        if a.min_margin is not None and abs(m) < a.min_margin:
            return False, "margin"
        if pts == 3 and a.min_margin3 is not None and m < a.min_margin3:
            return False, "margin3"
    return True, "ok"


def cmd_gate(a):
    """'확실할 때만 답하기': 자동 발로 판정한 judge-shots CSV 에 문턱값(모두 AND, 기본은 모두 꺼짐)을 걸어
    gate = answer/handover, gate_why, gate_points(답한 줄만 court_points, 자유투는 1) 를 적는다. 넘긴 줄은 사람에게.
    --truth-col(점수판 점수 차 1/2/3)이 있으면 답한 것 맞음/틀림·넘김 수와 '다 2점' 비교를 낸다."""
    from . import scorecheck as SC

    rows = SC.read_csv(a.judged)
    out, why_n = [], {}
    stats = {"answer": 0, "right": 0, "wrong": 0, "handover": 0, "all2_right": 0, "three": 0}
    for r in rows:
        r2 = dict(r)
        out.append(r2)
        ok, why = _gate_row(r, a)
        why_n[why] = why_n.get(why, 0) + 1
        is_ft = why == "ft"
        r2["gate"] = "answer" if ok else "handover"
        r2["gate_why"] = why
        r2["gate_points"] = (1 if is_ft else int(float(r["court_points"]))) if ok else ""
        stats["answer" if ok else "handover"] += 1
        if ok and r2["gate_points"] == 3:
            stats["three"] += 1
        truth = r.get(a.truth_col, "") if a.truth_col else ""
        if ok and truth not in ("", None):
            right = int(float(truth)) == r2["gate_points"]
            stats["right" if right else "wrong"] += 1
            if not is_ft and int(float(truth)) == 2:
                stats["all2_right"] += 1
            if not right:
                print(f"  틀림 {r.get('t_sec', '')} {r.get('team', '')}: 정답 {truth} 자동 {r2['gate_points']} ({why})")
    _write_csv(a.out, out)
    msg = (f"저장: {a.out} — 답함 {stats['answer']} (3점 {stats['three']}), 넘김 {stats['handover']}; "
           + ", ".join(f"{k} {v}" for k, v in sorted(why_n.items())))
    if a.truth_col:
        msg += f"; 답한 것 맞음 {stats['right']} 틀림 {stats['wrong']} (답한 야투를 다 2점이라 적으면 {stats['all2_right']} 맞음)"
    print(msg)


# ---------------------------------------------------------------- calibrate
def cmd_calibrate(a):
    spec = _spec(a.spec)
    frame = cv2.imread(a.image) if a.image else Video(a.video).frame_at(a.t)
    lm = C.landmarks(spec)
    order = [
        "L_baseline_bot", "L_corner3_baseline_bot", "L_key_baseline_bot", "L_key_baseline_top", "L_corner3_baseline_top",
        "L_baseline_top", "L_ft_bot", "L_ft_top", "L_corner3_arc_bot", "L_corner3_arc_top", "L_arc_top",
        "mid_sideline_bot", "mid_sideline_top", "center", "center_circle_bot", "center_circle_top",
    ]
    order += ["R_" + n[2:] for n in order if n.startswith("L_")]
    pts: dict[str, tuple[float, float]] = {}
    if a.out and Path(a.out).exists() and not a.fresh:
        pts = {k: tuple(v) for k, v in json.loads(Path(a.out).read_text(encoding="utf-8"))["image_points"].items()}
    idx = 0
    top, T = HG.render_topdown(spec, px_per_m=28)
    shown, s = _fit_window(frame)
    H = None
    state = {"click": None}

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x / s, y / s)

    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_mouse)
    print(__CALIB_HELP)
    while True:
        name = order[idx]
        if state["click"] is not None:
            pts[name] = state["click"]
            state["click"] = None
            idx = min(idx + 1, len(order) - 1)
            name = order[idx]
        view = shown.copy()
        if H is not None:
            HG.draw_court(view, np.diag([s, s, 1.0]) @ H, spec, (0, 255, 255), 1)
        for k, (u, v) in pts.items():
            cv2.circle(view, (int(u * s), int(v * s)), 5, (0, 0, 255), -1)
            _put(view, k, (int(u * s) + 6, int(v * s) - 6), 0.45)
        _put(view, f"[{idx + 1}/{len(order)}] click: {name}   n/p: next/prev  u: undo  f: fit  s: save  q: quit", (10, 28), 0.6, (0, 255, 255))
        ref = top.copy()
        for k, (x, y) in lm.items():
            u, v = HG.court_to_image(T, x, y)
            col = (0, 0, 255) if k == name else ((0, 200, 0) if k in pts else (120, 120, 120))
            cv2.circle(ref, (int(u), int(v)), 6 if k == name else 4, col, -1)
        cv2.imshow("calibrate", view)
        cv2.imshow("court reference (red = current)", ref)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("n"):
            idx = min(idx + 1, len(order) - 1)
        elif key == ord("p"):
            idx = max(idx - 1, 0)
        elif key == ord("u"):
            pts.pop(name, None)
        elif key == ord("f") or key == ord("s"):
            try:
                H, err = HG.fit_homography(pts, spec)
                if a.refine:
                    H, score = HG.refine_homography(frame, H, spec)
                    print(f"라인 정합 일치율 {score:.2f}")
                print(f"맞춤 완료: 점 {len(pts)}개, 평균 재투영 오차 {err:.1f}px. 노란 선이 실제 라인에 겹치는지 보세요.")
            except ValueError as e:
                print(e)
                H = None
            if key == ord("s") and H is not None:
                out = {"spec": spec.name, "source": a.image or a.video, "t_sec": a.t, "frame_size": [frame.shape[1], frame.shape[0]],
                       "image_points": {k: list(map(float, v)) for k, v in pts.items()}, "H_court_to_image": H.tolist()}
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"저장: {a.out}")
        elif key == ord("q") or key == 27:
            break
    cv2.destroyAllWindows()


def cmd_calib_edit(a):
    """캘리브레이션 JSON 을 열어 노란 코트 선을 마우스로 끌어 고친다. --lens 를 주면 렌즈 휨을 편 화면에서 고치고 그 화면 H 로 저장."""
    from . import calib_edit as CE

    spec = _spec(a.spec)
    H, d = _load_calib(a.calib)
    raw_v = Video(a.video)
    t = a.t if a.t is not None else float(d.get("t_sec") or 0.0)
    raw = raw_v.frame_at(t)
    lens = None
    if a.lens:
        from .lens import Lens, convert_h

        lens = Lens.load(a.lens)
        if lens.is_identity:
            lens = None
    if lens is not None:
        frame = lens.undistort(raw)
        if not (d.get("lens") and abs(float(d["lens"].get("k1", 0.0)) - lens.k1) < 1e-9):
            pts = d.get("image_points") or {}
            Hc = None
            if len(pts) >= 4:
                try:
                    Hc, _ = HG.fit_homography({k: tuple(lens.undistort_pts([v])[0]) for k, v in pts.items()}, spec)
                except ValueError:
                    Hc = None
            H = Hc if Hc is not None else convert_h(H, lens, spec)
    else:
        frame = raw
        if d.get("lens") and float(d["lens"].get("k1", 0.0)) != 0.0:
            sys.exit(f"{a.calib} 은 렌즈 휨을 편 화면 H 입니다. 같은 --lens 를 주세요.")
    out = Path(a.out or a.calib)
    if out.exists() and a.out is None:
        bak = out.with_name(out.stem + ".bak.json")
        if not bak.exists():
            bak.write_text(out.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"원래 파일 백업: {bak}")

    def save(Hn, strokes=None):
        lm = C.landmarks(spec)
        names = list(lm)
        uv = HG.project(Hn, [lm[n] for n in names])
        h, w = frame.shape[:2]
        keep = [i for i in range(len(names)) if 0 <= uv[i][0] < w and 0 <= uv[i][1] < h]
        img = uv[keep]
        if lens is not None:
            img = lens.distort_pts(img)  # image_points 는 늘 원본 화면 좌표 (다른 렌즈 값으로도 다시 맞출 수 있게)
        pts = {names[i]: [round(float(p[0]), 2), round(float(p[1]), 2)] for i, p in zip(keep, img) if np.all(np.isfinite(p))}
        o = dict(d)
        o.update({"spec": spec.name, "t_sec": t, "H_court_to_image": (Hn / Hn[2, 2]).tolist(), "image_points": pts,
                  "edited_with": "calib-edit"})
        if strokes is not None:
            o["drawn_lines"] = strokes  # 그은 선 (편집 화면 좌표, 다시 볼 때)
        if lens is not None:
            o["lens"] = lens.as_dict()
        else:
            o.pop("lens", None)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(o, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"저장: {out}")

    print("그리기: 화면의 흰 선 위를 마우스로 따라 그으세요 (곧은 선은 처음부터 끝까지 끌기, 3점 아크는 곡선을 따라 끌기).\n"
          "  그은 선마다 가장 가까운 코트 선 이름이 붙고(틀리면 Tab), 그은 선들에 코트 전체가 맞춰집니다. 4줄 이상 그으세요\n"
          "  (베이스라인, 사이드라인, 자유투 라인, 키 변, 3점 아크처럼 방향이 다른 선). 오른쪽 클릭: 그은 선 지우기.\n"
          "M: 끌기 모드(노란 선을 잡아 끌기)와 바꾸기, Z 되돌리기, R 처음으로, S 저장, Q 닫기 (저장 안 했으면 한 번 더 Q).")
    CE.run(frame, H, spec, save, WIN_MAX_W, title=f"calib-edit {Path(a.calib).name}")


__CALIB_HELP = """
캘리브레이션 방법
 1) 'court reference' 창의 빨간 점이 지금 찍을 지점입니다. 영상 창에서 그 지점을 클릭하세요.
 2) 화면에 안 보이는 지점은 n 으로 건너뛰세요 (p: 이전, u: 지우기).
 3) 4개 이상 찍고 f 를 누르면 노란 코트 라인이 겹쳐 보입니다. 실제 라인과 맞으면 s 로 저장.
    → 같은 직선 위의 점만 찍으면 안 됩니다. 베이스라인 점 + 자유투 라인 점처럼 섞어 주세요.
"""


# ---------------------------------------------------------------- track / overlay / shot
def _load_calib(path: str) -> tuple[np.ndarray, dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return np.array(d["H_court_to_image"], dtype=np.float64), d


_ANCHOR_VIDEOS: dict = {}


def _anchor_frame(raw_v, d: dict, calib_path: str):
    """캘리브레이션 JSON 의 화면 (t_sec). JSON 에 "video" 가 있으면 그 영상에서 읽는다 — 같은 체육관 다른 경기의 기준 화면을
    쓸 때 (실제 KBA: 한 라운드 6경기가 같은 체육관·같은 주 카메라). 상대 경로는 JSON 파일 폴더 기준으로도 찾는다."""
    src = d.get("video")
    if not src:
        return raw_v.frame_at(float(d["t_sec"]))
    path = Path(src)
    if not path.exists() and (Path(calib_path).parent / src).exists():
        path = Path(calib_path).parent / src
    if not path.exists():
        sys.exit(f"{calib_path}: 기준 화면 영상 {src} 이 없습니다")
    key = str(path.resolve())
    if key not in _ANCHOR_VIDEOS:
        _ANCHOR_VIDEOS[key] = Video(str(path))
    v = _ANCHOR_VIDEOS[key]
    if (v.width, v.height) != (raw_v.width, raw_v.height):
        sys.exit(f"{calib_path}: 기준 화면 영상 크기 {v.width}x{v.height} ≠ 대상 영상 {raw_v.width}x{raw_v.height}")
    return v.frame_at(float(d["t_sec"]))


def _sample_frames(v, start: float, end: float, n: int = 12) -> list:
    """구간 전체에서 띄엄띄엄 n 장 (방송 그래픽 찾기용). 못 읽는 프레임은 건너뛴다."""
    out = []
    for k in range(n):
        try:
            out.append(v.frame_at(start + (end - start) * k / n))
        except ValueError:
            pass
    return out


def _graphics_boxes(specs, shape) -> np.ndarray | None:
    """--graphics-box 값들(원본 화면 x,y,w,h 또는 {"boxes": [[x,y,w,h], ...], "reference_size": [w,h]} JSON 파일)을
    원본 화면 크기(shape)의 마스크로. 스코어버그처럼 늘 같은 자리에 있는 그래픽을 확실히 빼고 싶을 때 쓴다
    (자동 찾기는 카메라가 거의 안 움직이는 구간에서 '못 찾음'이 된다: 실제 B-LAB 앞 구간)."""
    if not specs:
        return None
    h, w = shape[:2]
    m = np.zeros((h, w), bool)
    for sp_ in specs:
        boxes, ref = [], None
        if str(sp_).lower().endswith(".json"):
            d = json.loads(Path(sp_).read_text(encoding="utf-8"))
            boxes, ref = d.get("boxes", []), d.get("reference_size")
        else:
            boxes = [[float(x) for x in str(sp_).split(",")]]
        sx, sy = (w / ref[0], h / ref[1]) if ref else (1.0, 1.0)
        for b in boxes:
            if len(b) != 4:
                sys.exit(f"--graphics-box 는 x,y,w,h 네 값이어야 합니다: {b}")
            x0, y0 = int(np.floor(b[0] * sx)), int(np.floor(b[1] * sy))
            x1, y1 = int(np.ceil((b[0] + b[2]) * sx)), int(np.ceil((b[1] + b[3]) * sy))
            m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    return m if m.any() else None


def _graphics_raw(raw_v, start: float, end: float, boxes, auto: bool = True) -> np.ndarray | None:
    """원본 화면 기준 방송 그래픽 자리 = 자동으로 찾은 곳(구간에서 띄엄띄엄 뽑은 화면) ∪ --graphics-box."""
    g = HG.graphics_mask(_sample_frames(raw_v, start, end)) if auto else None
    b = _graphics_boxes(boxes, (raw_v.height, raw_v.width))
    if g is None:
        return b
    return g if b is None else (g | b)


def _calib_on_canvas(H: np.ndarray, d: dict, frame_raw: np.ndarray, lens, spec, ignore) -> tuple[np.ndarray, float | None]:
    """원본 화면에서 맞춘 캘리브레이션 H 를 렌즈 휨을 편 화면(canvas) 용으로 바꾼다. (H, 일치율)

    사람이 찍은 점(image_points)이 있으면 그 점을 펴서 다시 맞추고, 없으면 H 를 옮긴 뒤 흰 라인에 다시 맞춘다."""
    from .lens import Lens, convert_h, convert_h_between

    dl = d.get("lens") or {}
    d_lens = (Lens(float(dl["k1"]), int(dl["width"]), int(dl["height"]), int(dl.get("pad", -1)))
              if dl and abs(float(dl.get("k1", 0.0))) > 1e-9 else None)
    if lens is None or lens.is_identity:
        # 휨 보정 없음(k1=0): 원본 화면 그대로. 다른 k1 로 편 화면에서 맞춘 캘리브레이션(frame-fit)이면 원본으로 옮긴다
        return (convert_h_between(H, d_lens, None, spec) if d_lens is not None else H), None
    if d_lens is not None and abs(d_lens.k1 - lens.k1) < 1e-9:
        return H, None  # 이미 편 화면에서 맞춘 캘리브레이션
    Hc = None
    pts = d.get("image_points") or {}
    if d_lens is not None:
        # 다른 k1 로 편 화면에서 맞춘 캘리브레이션 (줌에 따라 휨이 달라 화면마다 k1 을 따로 맞춘 것, gtt frame-fit)
        Hc = convert_h_between(H, d_lens, lens, spec)
    elif len(pts) >= 4:
        und = {k: tuple(lens.undistort_pts([v])[0]) for k, v in pts.items()}
        try:
            Hc, _ = HG.fit_homography(und, spec)
        except Exception:  # noqa: BLE001 — 점이 이상하면 H 를 옮기는 쪽으로
            Hc = None
    if Hc is None:
        Hc = convert_h(H, lens, spec)
    canvas = lens.undistort(frame_raw)
    Hc, sc, _ = HG.refine_best(canvas, Hc, spec, ignore=ignore, rounds=5, min_gain=0.002)
    return Hc, sc


def cmd_lens_fit(a):
    from . import lens as LN

    spec = _spec(a.spec)
    v = Video(a.video)
    samples = []
    for c in a.calib:
        H, d = _load_calib(c)
        if d.get("t_sec") is None:
            print(f"경고: {c} 에 t_sec 가 없어 뺌", file=sys.stderr)
            continue
        samples.append((_anchor_frame(v, d, c), H, f"{Path(c).name} ({float(d['t_sec']):.1f}s)"))
    if a.track:
        z = np.load(a.track, allow_pickle=False)
        ok = [i for i, (st, sc) in enumerate(zip(z["status"], z["line_score"]))
              if str(st) in ("ok", "recovered") and float(sc) >= a.min_score]
        if ok:
            pick = [ok[int(j)] for j in np.linspace(0, len(ok) - 1, min(a.n_extra, len(ok)))]
            for i in dict.fromkeys(pick):
                t = float(z["times"][i])
                samples.append((v.frame_at(t), z["H"][i], f"추적 {t:.1f}s ({float(z['line_score'][i]):.2f})"))
    if not samples:
        sys.exit("렌즈 휨을 잴 화면이 없습니다 (--calib 에 t_sec 가 있는 캘리브레이션, 또는 --track).")
    end = v.duration or 600.0
    graphics = _graphics_raw(v, 0.0, end, a.graphics_box)
    print(f"화면 {len(samples)}장: " + ", ".join(n for _, _, n in samples))
    print("방송 그래픽 자리: " + (f"{int(graphics.sum())}px 제외" if graphics is not None else "못 찾음(전부 사용)"))
    best, table = LN.fit_k1([(f, H) for f, H, _ in samples], spec, graphics_raw=graphics, log=print)
    r0 = dict((k, r) for k, r, _ in table).get(0.0)
    rb = dict((k, r) for k, r, _ in table)[best]
    lens = LN.Lens(best, v.width, v.height)
    print(f"\n가장 잘 맞는 k1 = {best:+.3f}  (라인까지 평균 {rb:.3f}px"
          + (f", 휨 보정 없음 {r0:.3f}px" if r0 is not None else "") + f")  편 화면 여백 {lens.pad}px")
    if r0 is not None and r0 - rb < 0.05:
        print("휨 보정으로 거의 나아지지 않습니다 → k1=0 (보정 안 함) 으로 저장")
        lens = LN.Lens(0.0, v.width, v.height, 0)
    for f, H, name in samples:
        _, _, sc, res, _ = LN.fit_on_canvas(f, H, lens, spec, graphics)
        print(f"  {name}: 일치율 {sc:.3f}, 라인까지 {res:.3f}px")
    lens.save(a.out)
    print(f"저장: {a.out}")


def _around_windows(path: str, before: float, after: float, start=None, end=None) -> list[tuple[float, float]]:
    """슛 CSV(t_sec)의 시각마다 [t-before, t+after] 창을 만들고 겹치는 창은 합친다."""
    from .scorecheck import read_csv

    ts = []
    for r in read_csv(path):
        try:
            ts.append(float(r["t_sec"]))
        except (KeyError, TypeError, ValueError):
            continue
    wins: list[list[float]] = []
    for t in sorted(ts):
        w0, w1 = max(0.0, t - before), t + after
        if start is not None:
            w0 = max(w0, start)
        if end is not None:
            w1 = min(w1, end)
        if w1 <= w0:
            continue
        if wins and w0 <= wins[-1][1]:
            wins[-1][1] = max(wins[-1][1], w1)
        else:
            wins.append([w0, w1])
    return [(w0, w1) for w0, w1 in wins]


def _track_around(a):
    """경기 전체 대신 슛 시각 앞뒤 창만 추적한다. 추적기 하나로 창들을 차례로 돌아, 앞 창에서 잡은 화면(키프레임)이 뒤 창을
    다시 찾을 때 기준이 된다. 창이 바뀔 때는 화면 전환처럼 놓친 상태로 보고 기준 화면·키프레임과 다시 맞춘다.
    (실제 KBA D201: 92분 전체를 0.2초 간격으로 돌리면 하루 가까이 걸렸고, 창마다 따로 새로 시작하면 창 시작 화면이
    캘리브레이션 화면과 카메라 자세가 달라 대부분 창에서 좌표가 0~1개였다)"""
    import copy

    wins = _around_windows(a.around, a.before, a.after, a.start, a.end)
    if not wins:
        sys.exit(f"{a.around} 에서 t_sec 를 하나도 못 읽었습니다.")
    print(f"슛 앞뒤 창 {len(wins)}개, 모두 {sum(w1 - w0 for w0, w1 in wins):.0f}초를 추적합니다", file=sys.stderr)
    # 방송 그래픽·안 변하는 자리는 짧은 창 하나(자유투처럼 카메라가 멈춘 장면)로 찾으면 코트까지 잡히므로, 창 전체에 걸쳐 고른 화면으로 찾는다
    raw_v = Video(a.video)
    mids = [(w0 + w1) / 2 for w0, w1 in wins]
    pick = [mids[int(i)] for i in np.unique(np.linspace(0, len(mids) - 1, min(24, len(mids))).round())]
    if len(pick) < 12:
        pick = list(np.linspace(wins[0][0], wins[-1][1], 12))
    raw_samples = []
    for t in pick:
        try:
            raw_samples.append(raw_v.frame_at(float(t)))
        except ValueError:
            pass
    b = copy.copy(a)
    b.around, b.windows, b.raw_samples = None, wins, raw_samples
    b.start, b.end = wins[0][0], wins[-1][1]
    return cmd_track_court(b)


def cmd_track_court(a):
    if getattr(a, "around", None):
        return _track_around(a)
    spec = _spec(a.spec)
    calibs = a.calib if isinstance(a.calib, list) else [a.calib or "configs/calib.json"]
    H0, d = _load_calib(calibs[0])
    raw_v = Video(a.video)
    lens = None
    if a.lens:
        from .lens import Lens, LensVideo

        lens = Lens.load(a.lens)
        if (lens.width, lens.height) != (raw_v.width, raw_v.height):
            sys.exit(f"렌즈 파일 해상도 {lens.width}x{lens.height} 가 영상 {raw_v.width}x{raw_v.height} 와 다릅니다.")
        print(f"렌즈 휨 보정 k1={lens.k1:+.3f} (편 화면 {lens.canvas_size[0]}x{lens.canvas_size[1]})", file=sys.stderr)
    v = LensVideo(raw_v, lens) if lens is not None else raw_v
    t_calib = float(d.get("t_sec") or 0.0)
    start = a.start if a.start is not None else t_calib
    end = a.end if a.end is not None else v.duration
    if end <= start:  # 길이를 모르는 영상
        end = start + 600
    # 방송 그래픽(스코어버그·로고) 찾기: 구간 전체에서 띄엄띄엄 12장을 뽑아 안 변하는 곳을 특징점에서 빼고(overlay),
    # 라인 정합·라인 보정에서도 뺀다(ignore: 그래픽의 흰 글자를 라인으로 쓰지 않고, 가려진 라인을 '틀림'으로 세지 않음)
    raw_samples = getattr(a, "raw_samples", None) or _sample_frames(raw_v, start, end)
    graphics_raw = HG.graphics_mask(raw_samples) if not a.no_graphics_mask else None
    boxes = _graphics_boxes(a.graphics_box, (raw_v.height, raw_v.width))
    if boxes is not None:
        graphics_raw = boxes if graphics_raw is None else (graphics_raw | boxes)
    if lens is not None:
        from .lens import canvas_ignore

        ignore = canvas_ignore(lens, graphics_raw)
        samples = [lens.undistort(f) for f in raw_samples]
    else:
        ignore = graphics_raw
        samples = raw_samples
    print("방송 그래픽 자리: " + (f"{int(graphics_raw.sum())}px 라인 정합에서 제외" if graphics_raw is not None else "못 찾음"),
          file=sys.stderr)
    frame_c = v.frame_at(t_calib)  # 캘리브레이션 H 는 이 화면에서 맞춘 것
    frame0 = frame_c if abs(start - t_calib) < 1e-3 else v.frame_at(start)
    if lens is not None:
        H0, sc0 = _calib_on_canvas(H0, d, raw_v.frame_at(t_calib), lens, spec, ignore)
        print(f"캘리브레이션 {calibs[0]} → " + ("휨 보정 없음(k1=0), 그대로 씀" if sc0 is None
                                              else f"편 화면에서 다시 맞춤 (일치율 {sc0:.2f})"), file=sys.stderr)
    sm = HG.StaticMask.from_frames(samples)
    overlay = sm.mask(frame0.shape[:2])
    if overlay is not None and lens is not None and lens.invalid_mask() is not None:
        overlay = overlay.copy()
        overlay[cv2.dilate(lens.invalid_mask().astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 0  # 검정 여백 경계는 특징점 아님
    # 첫 기준(앵커)은 반드시 캘리브레이션한 그 화면과 그 H 로 만든다
    trk = HG.CourtTracker(H0, frame_c, spec, refine_every=a.refine_every, overlay_mask=overlay, min_score=a.min_score,
                          ignore=ignore, max_cam_px=getattr(a, "max_cam_px", 0.0),
                          consensus_line_frac=getattr(a, "consensus_line_frac", 0.25),
                          consensus_max_shift_m=getattr(a, "consensus_max_shift_m", 7.0))
    # 다른 화면(예: 반대쪽 골대)에서 맞춘 캘리브레이션은 다시 찾을 때의 기준(앵커)으로 쓴다
    # 사람이 맞춘 화면은 그 시각의 정답이기도 하다: (시각, H, 회색 화면). 추적 결과에 그 시각으로 그대로 넣고,
    # 그 직후 샘플에서 추적이 놓쳐 있으면 이 화면에서 이어 붙여 다시 잡는다.
    cal_list = [(t_calib, H0, cv2.cvtColor(frame_c, cv2.COLOR_BGR2GRAY))]
    for c in calibs[1:]:
        Hc, dc = _load_calib(c)
        if dc.get("t_sec") is None:
            # 시각이 없으면 어느 화면의 H 인지 모른다 → 엉뚱한 화면과 짝지어지지 않게 뺀다
            print(f"경고: {c} 에 t_sec(캘리브레이션한 화면 시각)가 없어 뺌", file=sys.stderr)
            continue
        tc = float(dc["t_sec"])
        try:
            fc = v.frame_at(tc)
        except ValueError:
            print(f"경고: {c} 의 시각 프레임을 못 읽어 기준에서 뺌", file=sys.stderr)
            continue
        if lens is not None:
            Hc, scc = _calib_on_canvas(Hc, dc, raw_v.frame_at(tc), lens, spec, ignore)
            print(f"캘리브레이션 {c} → " + ("휨 보정 없음(k1=0), 그대로 씀" if scc is None
                                         else f"편 화면에서 다시 맞춤 (일치율 {scc:.2f})"), file=sys.stderr)
        trk.add_anchor(fc, Hc)
        cal_list.append((tc, Hc, cv2.cvtColor(fc, cv2.COLOR_BGR2GRAY)))
    for tc, _, _ in cal_list:
        print(f"캘리브레이션 {fmt_time(tc)} ({tc:.2f}s) → 그 시각 좌표로 넣음", file=sys.stderr)
    print(f"기준 화면(캘리브레이션) {len(trk.anchors)}개", file=sys.stderr)
    _print_cams(trk.cams)

    def strong(Hr, sc):
        return Hr is not None and trk.last_inliers >= 80 and sc >= trk.min_score

    if frame0 is frame_c:
        times, Hs, scores, status = [start], [H0], [1.0], ["calib"]
        last_good, last_good_gray = H0, cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    else:
        # 시작 시각이 캘리브레이션 시각과 다르면 캘리브레이션 H 를 시작 화면에 그대로 쓰면 안 된다(카메라가 움직였을 수 있음).
        # 기준 화면들과 맞춰 시작 화면의 H 를 찾고, 못 찾으면 놓친 상태로 시작해 다음 샘플부터 다시 찾는다.
        Hr, sc = trk.relocalize(frame0)
        if strong(Hr, sc) or (Hr is not None and sc >= a.recover_score):
            trk.reset(Hr, frame0)
            times, Hs, scores, status = [start], [Hr], [sc], ["recovered"]
            last_good, last_good_gray = Hr, cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
        else:
            trk.reset(H0, frame0)
            trk.lost = True
            times, Hs, scores, status = [start], [np.full((3, 3), np.nan)], [0.0], ["lost"]
            last_good, last_good_gray = H0, cv2.cvtColor(frame_c, cv2.COLOR_BGR2GRAY)
            print(f"시작 화면({fmt_time(start)})을 기준 화면과 맞추지 못해 놓친 상태로 시작합니다", file=sys.stderr)

    prev_good_gray = last_good_gray if status[0] != "lost" else None
    support = [tuple(trk.last_support) + (0,) * (3 - len(trk.last_support))]
    # 좌표를 못 낸 짧은 구간(coast)을 앞뒤 정상 화면 사이에서 메우기 위해, 마지막 정상 화면 뒤의 샘플 화면을 모아 둔다
    gap: list | None = [] if prev_good_gray is not None else None  # [(샘플 번호, 회색 화면)], None = 메우기 포기
    n_bridged = 0
    n_consensus = 0
    lost_run = 0  # 연달아 놓친 샘플 수
    # 진단용: 샘플마다 추적기가 들고 있던 위치(좌표를 못 낸 coast 도 화면 이동으로 예측한 H). 확인 안 된 값이라 판정에는 안 쓴다
    preds = [Hs[0].copy()]
    wins = getattr(a, "windows", None)

    def samples():
        if not wins:
            for x in v.iterate_between(step=a.step, start=start + a.step, end=a.end):
                yield (False,) + x
            return
        for k, (w0, w1) in enumerate(wins):
            for j, x in enumerate(v.iterate_between(step=a.step, start=w0 + (a.step if k == 0 else 0.0), end=w1)):
                yield (k > 0 and j == 0,) + x

    for new_win, t, frame, between in samples():
        if t <= start:
            continue
        if new_win:
            # 다음 슛 창으로 건너뜀: 화면 이동이 끊겼으니 놓친 상태로 보고 기준 화면·키프레임(앞 창들에서 쌓인 것 포함)과 다시 맞춘다
            trk.lost = True
            lost_run = 0
            gap = None
        r = trk.update(frame, between)
        if r.status == "coast" and trk.coast_n % a.reloc_every == 0:
            # 좌표를 못 내는 동안 주기적으로 기준 화면·키프레임과 맞춰 본다: 틀린 곳(반대쪽 골대 등)에 붙어 있었다면
            # 여기서 바로잡히고, 라인이 약해 못 잡던 화면도 기준 화면에서 옮겨 와 다시 맞추면 잡히는 경우가 많다
            Hr, sc = trk.relocalize(frame)
            if strong(Hr, sc) or (Hr is not None and sc >= max(a.recover_score, 0.75)):
                trk.reset(Hr, frame)
                r = HG.TrackResult(Hr, sc, "recovered")
            elif a.consensus and (Hc := trk.consensus(frame.shape, frame=frame, pred=trk.H.copy())) is not None:
                # 라인으로는 확인 못 해도 서로 다른 시각의 기준 화면 둘 이상이 같은 자리를 가리킨다
                trk.reset(Hc, frame)
                r = HG.TrackResult(Hc, sc, "consensus")
                n_consensus += 1
        elif r.status == "cut" or (r.status == "lost" and (lost_run < 5 or lost_run % a.lost_every == 0)):
            # 화면 전환(리플레이·광고) 뒤: 기준 화면·키프레임과 맞춰 다시 찾는다
            # (오래 놓쳐 있으면 --lost-every 샘플마다만: 클로즈업·광고가 길게 이어질 때 매 샘플 다시 찾기가 가장 느림)
            Hr, sc = trk.relocalize(frame)
            Hc = trk.consensus(frame.shape, frame=frame) if a.consensus else None
            if not strong(Hr, sc) and (Hr is None or sc < a.recover_score) and Hc is not None:
                trk.reset(Hc, frame)
                r = HG.TrackResult(Hc, sc, "consensus")
                n_consensus += 1
            elif not strong(Hr, sc) and (Hr is None or sc < a.recover_score):
                # 마지막으로 잘 맞던 화면과 거의 같은 화면으로 돌아왔을 때만 그 H 에서 라인 정합 (멀리 이동한 화면에 억지로 맞추지 않음)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                F, n = HG.frame_to_frame(last_good_gray, gray, trk.orb, trk.matcher, mask=overlay, return_inliers=True)
                Hr, sc = None, 0.0
                if F is not None and n >= 80:
                    Hr, sc, sup = HG.refine_homography(frame, F @ last_good, spec, return_support=True, ignore=ignore)
                    if not trk.supported(sup) or not trk.sane(Hr, frame.shape):
                        Hr, sc = None, 0.0
            if strong(Hr, sc) or (Hr is not None and sc >= a.recover_score):
                trk.reset(Hr, frame)
                r = HG.TrackResult(Hr, sc, "recovered")
        if r.status not in ("ok", "recovered"):
            # 바로 앞에 사람이 맞춘 화면이 있으면 그 화면에서 화면 이동으로 이어 붙여 다시 잡는다
            for tc, Hc, gc in cal_list:
                if 0 < t - tc <= a.step + 1e-6:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    F, n = HG.frame_to_frame(gc, gray, trk.orb, trk.matcher, mask=overlay, return_inliers=True)
                    if F is None or n < 80:
                        continue
                    Hr, sc, sup = HG.refine_homography(frame, F @ Hc, spec, return_support=True, ignore=ignore)
                    if sc >= a.min_score and trk.supported(sup) and trk.sane(Hr, frame.shape):
                        trk.reset(Hr, frame)
                        r = HG.TrackResult(Hr, sc, "recovered")
                        break
        if r.status in ("ok", "recovered"):
            last_good, last_good_gray = r.H, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lost_run = lost_run + 1 if r.status == "lost" else 0
        times.append(t)
        Hs.append(r.H if r.H is not None else np.full((3, 3), np.nan))
        preds.append(trk.H.copy() if not trk.lost else np.full((3, 3), np.nan))
        scores.append(r.line_score)
        status.append(r.status)
        support.append(tuple(trk.last_support) + (0,) * (3 - len(trk.last_support)))
        if a.bridge > 0:
            if r.status == "coast":
                if gap is not None:
                    gap.append((len(times) - 1, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
                    if t - times[gap[0][0] - 1] > a.bridge:
                        gap = None
            elif r.status in ("ok", "recovered"):
                if gap:
                    i0 = gap[0][0] - 1  # 구간 앞의 정상 샘플
                    if np.all(np.isfinite(Hs[i0])) and status[i0] in ("ok", "recovered", "calib"):
                        grays = [prev_good_gray] + [g for _, g in gap] + [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)]
                        filled = HG.bridge_gap(grays, Hs[i0], r.H, spec, trk.orb, trk.matcher, mask=overlay, ok=trk.sane)
                        for (j, _), Hj in zip(gap, filled):
                            if Hj is not None:
                                Hs[j], status[j] = Hj, "bridged"
                                n_bridged += 1
                gap = []
                prev_good_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gap = None  # 화면 전환·놓침: 이동이 끊겼으니 메우지 않는다
        if len(times) % int(max(1, 60 / a.step)) == 0:
            print(f"{fmt_time(t)} 상태={r.status} 라인일치={r.line_score:.2f}", file=sys.stderr)
    # 사람이 맞춘 화면을 그 시각 그대로 넣는다 (같은 프레임 샘플이 있으면 바꾸고, 없으면 끼워 넣는다)
    half = 0.5 / (v.fps or 30.0)
    for tc, Hc, _ in cal_list:
        if not (times[0] - half <= tc <= times[-1] + half):
            continue
        i = int(np.argmin(np.abs(np.array(times) - tc)))
        if abs(times[i] - tc) <= half:
            Hs[i], status[i], scores[i] = Hc, "calib", 1.0
        else:
            times.append(tc)
            Hs.append(Hc)
            preds.append(Hc)
            scores.append(1.0)
            status.append("calib")
            support.append((0, 0, 0))
    order = np.argsort(np.array(times), kind="stable")
    times, Hs, scores = [times[i] for i in order], [Hs[i] for i in order], [scores[i] for i in order]
    preds = [preds[i] for i in order]
    status, support = [status[i] for i in order], [support[i] for i in order]
    # support: 샘플마다 (보이는 라인 줄, 맞은 줄, 방향 엇갈림) — 틀린 정합을 찾을 때 본다
    extra = {}
    if lens is not None:
        extra["lens"] = json.dumps(lens.as_dict())  # H 는 렌즈 휨을 편 화면(canvas) 좌표 → 원본 화면 점은 lens 로 옮겨 쓴다
    if ignore is not None:
        extra["ignore"] = np.packbits(ignore.astype(bool))
        extra["ignore_shape"] = np.array(ignore.shape)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    # 샘플마다 '캘리브레이션 카메라 자리에서 돌리기·당기기로 흉내 낸 차이(px)' — 큰 값은 비틀린 H (진단·판정에서 거름)
    cam_px = np.array([trk.camera_px(H, frame0.shape) if np.all(np.isfinite(H)) else np.nan for H in Hs])
    if trk.cams:
        extra["cam_C"] = np.stack(trk.cams)
    np.savez_compressed(a.out, times=np.array(times), H=np.stack(Hs), H_pred=np.stack(preds), line_score=np.array(scores),
                        status=np.array(status),
                        support=np.array(support, dtype=int).reshape(-1, 3), spec=spec.name, cam_px=cam_px,
                        frame_shape=np.array(frame0.shape[:2]), **extra)
    ok = sum(s in _GOOD for s in status)
    print(f"저장: {a.out}  (" + (f"슛 앞뒤 창 {len(wins)}개, " if wins else "") + f"프레임 {len(times)}개 중 코트 좌표 있음 {ok}개, 빠른 패닝 이어 붙임 {trk.chained}번, "
          f"앞뒤 정상 화면 사이 메움 {n_bridged}개, 기준 화면 여러 개 일치로 찾음 {n_consensus}개"
          f" (흰 선과 어긋나 버림 {trk.consensus_rejected}개, 화면 이동과 다른 쪽 코트라 버림 {trk.shift_rejected}개,"
          f" 카메라 자리와 안 맞아 버림 {trk.camera_rejected}개))")
    _print_cam_stats(status, cam_px, getattr(a, "max_cam_px", 0.0) or 8.0)


def _print_cams(cams) -> None:
    """캘리브레이션 화면들에서 푼 카메라 자리. 같은 중계 카메라면 서로 1~2m 안이어야 한다 (멀면 캘리브레이션 하나가 틀렸거나 다른 카메라)."""
    for k, C in enumerate(cams):
        print(f"카메라 자리 (캘리브레이션 {k + 1}): x={C[0]:.1f} y={C[1]:.1f} 높이={C[2]:.1f} m", file=sys.stderr)
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            print(f"  캘리브레이션 {i + 1}↔{j + 1} 카메라 자리 차이 {np.linalg.norm(cams[i] - cams[j]):.2f} m", file=sys.stderr)


def _print_cam_stats(status, cam_px, max_px: float) -> None:
    st = np.array(status).astype(str)
    cam_px = np.asarray(cam_px, float)
    for s_ in sorted(set(st)):
        r = cam_px[(st == s_) & np.isfinite(cam_px)]
        if len(r):
            print(f"  {s_}: 카메라 차이 중앙 {np.median(r):.1f}px, 90% {np.percentile(r, 90):.1f}px, "
                  f"{max_px:g}px 넘음 {int((r > max_px).sum())}/{len(r)}", file=sys.stderr)


class _CourtLookup:
    """시각 → 코트 변환. 추적 결과(npz)에 렌즈 휨 보정(lens)이 있으면 H 는 편 화면(canvas) 좌표이므로
    화면은 undistort(), 원본 화면에서 찍은 점은 to_canvas() 로 옮겨 쓴다. ignore: 라인 정합에서 뺀 자리(방송 그래픽 등)."""

    def __init__(self, calib: str | None, track: str | None):
        self.fixed, d = _load_calib(calib) if calib else (None, {})
        self.track = np.load(track, allow_pickle=False) if track else None
        self.lens = None
        self.ignore = None
        dl = d.get("lens") or {}
        if self.track is None and dl and abs(float(dl.get("k1", 0.0))) > 1e-9:
            # 편 화면에서 맞춘 캘리브레이션 (frame-fit·calib-edit): 찍은 점은 그 렌즈로 펴서 쓴다
            from .lens import Lens

            self.lens = Lens(float(dl["k1"]), int(dl["width"]), int(dl["height"]), int(dl.get("pad", -1)))
        if self.track is not None:
            if "lens" in self.track.files:
                from .lens import Lens

                d = json.loads(str(self.track["lens"]))
                self.lens = Lens(float(d["k1"]), int(d["width"]), int(d["height"]), int(d["pad"]))
            if "ignore" in self.track.files:
                shp = tuple(int(x) for x in self.track["ignore_shape"])
                self.ignore = np.unpackbits(self.track["ignore"])[: shp[0] * shp[1]].reshape(shp).astype(bool)

    def add_graphics(self, raw_mask: np.ndarray | None) -> None:
        """원본 화면 기준 그래픽 마스크(--graphics-box·자동 찾기)를 ignore 에 더한다 (렌즈 보정이면 편 화면으로 옮겨서)."""
        if raw_mask is None:
            return
        if self.lens is not None:
            from .lens import canvas_ignore

            m = canvas_ignore(self.lens, raw_mask)
        else:
            m = raw_mask
        if self.ignore is not None and self.ignore.shape != m.shape:
            return
        self.ignore = m if self.ignore is None else (self.ignore | m)

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        return self.lens.undistort(frame) if self.lens is not None else frame

    def to_canvas(self, u: float, v: float) -> tuple[float, float]:
        if self.lens is None:
            return u, v
        p = self.lens.undistort_pts([[u, v]])[0]
        return float(p[0]), float(p[1])

    def to_raw(self, u: float, v: float) -> tuple[float, float]:
        if self.lens is None:
            return u, v
        p = self.lens.distort_pts([[u, v]])[0]
        return float(p[0]), float(p[1])

    def nearest(self, t: float, tol: float = 0.6) -> tuple[np.ndarray | None, float]:
        """(H, 그 H 가 계산된 시각과의 차이 초). 고정 캘리브레이션이면 차이 0.

        tol 안에서 좌표가 있는(NaN 이 아닌) 샘플 중 가장 가까운 것. 가장 가까운 샘플이 coast 라도 바로 옆 샘플이
        ok 면 그것을 쓴다 (실제 영상 309.5s: 309.4s 는 coast, 309.6s 는 ok)."""
        if self.track is not None:
            times = self.track["times"]
            Hs = self.track["H"]
            d = np.abs(times - t)
            good = (d <= tol) & np.all(np.isfinite(Hs.reshape(len(Hs), -1)), axis=1)
            if not good.any():
                return None, 0.0
            i = int(np.flatnonzero(good)[np.argmin(d[good])])
            return Hs[i], float(times[i] - t)
        return self.fixed, 0.0

    def at(self, t: float, tol: float = 0.6) -> np.ndarray | None:
        return self.nearest(t, tol)[0]

    def shape(self, v) -> tuple[int, int]:
        """H 가 쓰는 화면 크기 (높이, 폭): 렌즈 휨 보정이면 편 화면(canvas)."""
        if self.track is not None and "frame_shape" in self.track.files:
            return tuple(int(x) for x in self.track["frame_shape"])
        if self.lens is not None:
            w, h = self.lens.canvas_size
            return int(h), int(w)
        return int(v.height), int(v.width)

    def cams(self, spec, shape) -> list:
        """캘리브레이션 화면들의 카메라 자리 (추적 때 저장한 것, 없으면 추적 결과의 calib 샘플에서 푼다)."""
        if not hasattr(self, "_cams"):
            self._cams = []
            if self.track is not None:
                if "cam_C" in self.track.files:
                    self._cams = [np.asarray(c, float) for c in self.track["cam_C"]]
                else:
                    st = self.track["status"].astype(str)
                    for H in self.track["H"][st == "calib"]:
                        p = HG.camera_pose(H, shape, spec)
                        if p is not None and not any(np.linalg.norm(p[2] - c) < 0.05 for c in self._cams):
                            self._cams.append(p[2])
        return self._cams

    def cam_px(self, H, spec, shape) -> float:
        cams = self.cams(spec, shape)
        if H is None or not cams:
            return float("nan")
        rs = [r for r in (HG.camera_fit_px(H, shape, C, spec) for C in cams) if not np.isnan(r)]
        return float(min(rs)) if rs else float("nan")


_GOOD = ("ok", "recovered", "calib", "bridged", "consensus")
_CALL_KEYS = ("points", "zone", "zone_kr", "side", "hand_side", "dist_to_rim_m", "margin_m", "near_line", "court_x", "court_y",
              "ft_spot", "margin_sigma_m", "on_line", "foot_point", "line_snap_px", "line_hidden")
_VERIFIED = ("ok", "recovered", "calib")  # 그 화면 흰 라인으로 확인된 것 (multi-view 의 기준 화면으로 씀)


def _read_motions(v, look, i0: int, i1: int, keep: set, every: int, mask=None, orb=None, matcher=None):
    """프레임 i0~i1 을 차례로 읽으며, every 간격 프레임과 keep 프레임 사이의 화면 변환을 구한다.
    반환: (남긴 프레임 번호들, 이웃끼리의 변환들 (len-1, 실패는 None)). 화면은 렌즈 보정 화면(canvas) 기준."""
    idx = sorted(set(range(i0, i1 + 1, max(1, every))) | {i0, i1} | {k for k in keep if i0 <= k <= i1})
    kept, motions = [], []
    sub = max(1, int(round(v.fps / 30.0)))  # 빠른 패닝이면 1/30초 간격 사이 프레임으로 이어 붙인다
    v.cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    prev, between = None, []
    want = set(idx)
    for i in range(i0, i1 + 1):
        ok, frame = v.cap.read()
        if not ok:
            break
        if i not in want:
            if (i - (kept[-1] if kept else i0)) % sub == 0:
                between.append(cv2.cvtColor(look.undistort(frame), cv2.COLOR_BGR2GRAY))
            continue
        g = cv2.cvtColor(look.undistort(frame), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            motions.append(HG.pair_motion(prev, g, between, orb, matcher, mask=mask))
        kept.append(i)
        prev, between = g, []
    return kept, motions


def _court_at_shot(look, v, t: float, spec, uv=None, window: float = 8.0, step: float = 0.1, agree_m: float = 0.2,
                   near_s: float = 0.6, min_score: float = 0.65, max_cam_px: float = 0.0,
                   off_court_m: float = 1.0, side: str | None = None,
                   far_m: float = 1.5, one_way_s: float = 3.0) -> tuple[np.ndarray | None, dict]:
    """슛 시각 t 의 코트 변환 (H, 정보). 추적 결과에 그 프레임 좌표가 없으면(coast·lost) 앞뒤 정상 샘플에서 화면 이동으로 이어 온다.

    - 그 프레임에 좌표가 있으면 그대로 ("track").
    - 앞(window 초 안 마지막 정상)과 뒤(첫 정상)에서 각각 화면 이동만으로 t 까지 따라온 두 H 가 발 자리에서 agree_m 안으로
      같은 곳을 가리키면 둘의 평균 ("two-way"). 서로 따로 구한 두 길이 만나야 하므로 한쪽 이동 계산이 틀린 경우는 걸러진다.
      (실제 B-LAB: 스코어버그 바로 위 슛 장면에서 라인이 적게 보여 3~4초씩 좌표를 못 냈다 — 18건 중 6건)
    - 한쪽뿐이거나 둘이 어긋나면: near_s 초 안의 가까운 쪽 이동은 그대로 믿고 ("near"), 그보다 멀면 그 H 를 그 화면 흰 라인에
      다시 맞춰 추적과 같은 기준(일치율 min_score, 보이는 줄 대부분 맞고 방향 엇갈림)을 통과할 때만 ("verified").
    - 그래도 안 되면 앞뒤 2분 안의 정상 화면들과 직접 맞춰 여러 장이 같은 답을 낼 때만 ("multi-view", _multi_view).
    - 그래도 안 되면, one_way_s 초 안의 한쪽 길 H 로 그린 키·자유투 라인·아크·코너 직선이 그 화면 흰 선과 절반 넘게 맞을 때
      ("one-way"). 슛 순간은 패닝·줌으로 흐려 라인 정합 일치율이 0.3 대로 떨어지기 쉽다 (실제 KBA D201 181·529.6·1038.5s:
      1~2초 전까지 정상이었는데 슛 직전 팬·줌에서 놓침). 이어 온 시간만큼 _judge 가 라인 근처 기준을 넓힌다.
    - 아니면 None.
    정보: h_source, h_gap_s(가장 가까운 정상 샘플까지 초), h_agree_m(두 길·여러 화면의 발 자리 차이 m), h_votes,
    h_cam_px(고른 H 가 캘리브레이션 카메라 자리에서 얼마나 흉내 나는가 px), h_reject(버린 출처와 이유).

    어느 출처든 (1) 발 자리가 코트 밖 off_court_m 넘게 나가거나 (2) 공격 방향(side)을 알 때 발 자리가 그 림에서 하프라인
    너머 far_m 보다 멀거나 (3) max_cam_px > 0 이고 캘리브레이션 화면들의 카메라 자리에서 돌리기·당기기로 그 안으로 만들 수
    없는 H 면 버리고 다음 출처로 간다.
    (실제 B-LAB holdout 383·414·447·529s: 틀린 H 가 발을 반대쪽 골대 근처로 옮겨 '탑 3점, 라인까지 11~18m' 로 냈다.
    그 H 들은 카메라 자리가 캘리브레이션과 같아 반대쪽 골대 쌍둥이가 아니라 팬·줌만 틀린 H 였고 (쌍둥이면 카메라가 코트 건너편),
    오른쪽 키를 실제 왼쪽 키 위에 얹어 키 선은 맞는다. 그래서 (2) 는 흰 선이 맞아도 버린다. 180° 돌려 쓰면 키 근처 슛은 점수가
    맞지만 키에서 먼 발은 틀린다 — 529s 레이업이 6m. 하프라인 너머 버저비터는 좌표 없음 → 사람 판정)"""
    info = {"h_source": "none", "h_gap_s": "", "h_agree_m": "", "h_votes": "", "h_cam_px": "", "h_reject": ""}
    if look.track is None:
        info["h_source"] = "calib"
        return look.fixed, info
    times, Hs, st = look.track["times"], look.track["H"], look.track["status"]
    fin = np.all(np.isfinite(Hs.reshape(len(Hs), -1)), axis=1)
    good = fin & np.isin(st.astype(str), _GOOD)
    shape = look.shape(v)
    saved = look.track["cam_px"] if "cam_px" in look.track.files and "cam_C" in look.track.files else None
    rejects: list[str] = []
    cache: dict[int, bool] = {}

    def sample_ok(i: int) -> bool:
        """추적 샘플 i 의 H 가 카메라 자리와 맞는가 (모르면 통과)."""
        if max_cam_px <= 0:
            return True
        if i not in cache:
            r = float(saved[i]) if saved is not None else look.cam_px(Hs[i], spec, shape)
            cache[i] = not (np.isfinite(r) and r > max_cam_px)
        return cache[i]

    shot_frame: list = []

    def frame_t() -> np.ndarray:
        if not shot_frame:
            shot_frame.append(look.undistort(v.frame_at(t)))
        return shot_frame[0]

    far_d = spec.length / 2 - spec.rim_from_baseline + far_m

    def take(src: str, Hx):
        """출처 src 의 H 를 검사해 쓸 수 있으면 그대로 돌려준다. 못 쓰면 None (이유는 h_reject)."""
        why = None
        if uv is not None:
            x, y = HG.image_to_court(Hx, *uv)
            if not (-off_court_m <= x <= spec.length + off_court_m and -off_court_m <= y <= spec.width + off_court_m):
                why = f"코트밖({x:.1f},{y:.1f})"
            elif side in ("left", "right"):
                rx, ry = spec.rim(side)
                d = float(np.hypot(x - rx, y - ry))
                if d > far_d:
                    why = f"반대쪽코트(공격 림까지 {d:.1f}m)"
        r = look.cam_px(Hx, spec, shape) if max_cam_px > 0 else float("nan")
        if why is None and np.isfinite(r) and r > max_cam_px:
            why = f"카메라{r:.0f}px"
        if why is not None:
            rejects.append(f"{src}:{why}")
            info["h_reject"] = "; ".join(rejects)
            return None
        info["h_cam_px"] = round(r, 1) if np.isfinite(r) else ""
        info["h_source"] = src
        return Hx

    half = 0.5 / (v.fps or 30.0)
    exact = np.flatnonzero(fin & (np.abs(times - t) <= half))
    if len(exact):
        i = int(exact[np.argmin(np.abs(times[exact] - t))])
        Hx = take("track", Hs[i])
        if Hx is not None:
            info["h_gap_s"] = 0.0
            return Hx, info
    before = np.flatnonzero(good & (times < t) & (times >= t - window))
    after = np.flatnonzero(good & (times > t) & (times <= t + window))
    ia = next((int(i) for i in before[::-1] if sample_ok(int(i))), None)
    ib = next((int(i) for i in after if sample_ok(int(i))), None)
    if len(before) and ia != int(before[-1]):
        rejects.append(f"앞 샘플 {times[int(before[-1])]:.1f}s:카메라")
    if len(after) and ib != int(after[0]):
        rejects.append(f"뒤 샘플 {times[int(after[0])]:.1f}s:카메라")
    info["h_reject"] = "; ".join(rejects)
    mask = None
    if look.ignore is not None:
        mask = np.where(cv2.dilate(look.ignore.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0, 0, 255).astype(np.uint8)
    orb = HG.make_orb()
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    if ia is None and ib is None:
        return _multi_view(look, v, t, frame_t(), spec, uv, mask, orb, matcher, info, agree_m=agree_m,
                           sample_ok=sample_ok, accept=take)
    gaps = [abs(t - times[i]) for i in (ia, ib) if i is not None]
    info["h_gap_s"] = round(float(min(gaps)), 2)
    fps = v.fps or 30.0
    it = int(round(t * fps))
    i0 = int(round(times[ia] * fps)) if ia is not None else it
    i1 = int(round(times[ib] * fps)) if ib is not None else it
    kept, motions = _read_motions(v, look, i0, i1, {it}, int(round(step * fps)), mask, orb, matcher)
    if it not in kept:
        return None, info
    k = kept.index(it)
    Hf = Hb = None
    if ia is not None:
        Hf = Hs[ia] / Hs[ia][2, 2]
        for F in motions[:k]:
            if F is None:
                Hf = None
                break
            Hf = F @ Hf
            Hf = Hf / Hf[2, 2]
    if ib is not None:
        Hb = Hs[ib] / Hs[ib][2, 2]
        for F in reversed(motions[k:]):
            if F is None:
                Hb = None
                break
            Hb = np.linalg.inv(F) @ Hb
            Hb = Hb / Hb[2, 2]
    if Hf is not None and Hb is not None:
        if uv is not None:
            pf = np.array(HG.image_to_court(Hf, *uv))
            pb = np.array(HG.image_to_court(Hb, *uv))
            dm = float(np.linalg.norm(pf - pb))
        else:
            dm = HG.h_distance(Hf, Hb, (v.height, v.width), spec) * 0.05
        info["h_agree_m"] = round(dm, 3)
        Hm = 0.5 * (Hf + Hb)
        Hm = Hm / Hm[2, 2]
        if dm <= agree_m and (Hx := take("two-way", Hm)) is not None:
            return Hx, info
    # 한쪽 길만: 가까우면 그대로, 멀면 그 화면 라인에 다시 맞춰 확인
    cands = sorted([(abs(t - times[i]), Hx) for i, Hx in ((ia, Hf), (ib, Hb)) if i is not None and Hx is not None],
                   key=lambda c: c[0])
    if cands and cands[0][0] <= near_s and (Hx := take("near", cands[0][1])) is not None:
        return Hx, info
    frame = frame_t()
    for _, Hx in cands:
        Hr, sc, sup = HG.refine_rounds(frame, Hx, spec, ignore=look.ignore)
        if (sc >= min_score and HG.support_ok(sup) and HG.h_distance(Hr, Hx, frame.shape, spec) <= 10.0
                and (Hv := take("verified", Hr)) is not None):
            return Hv, info
    Hm, info = _multi_view(look, v, t, frame, spec, uv, mask, orb, matcher, info, agree_m=agree_m,
                           sample_ok=sample_ok, accept=take)
    if Hm is not None:
        return Hm, info
    # 한쪽 길만 몇 초: 그 H 로 그린 키·아크 등이 슛 화면 흰 선과 절반 넘게 맞으면 쓴다
    for gap, Hx in cands:
        if gap > one_way_s:
            continue
        e = HG.line_evidence(frame, Hx, spec, look.ignore, tol=8.0)
        if e["n_vis_d"] < 2 or e["n_good_d"] < 0.5 * e["n_vis_d"] or HG.lines_contradict(frame, Hx, spec, look.ignore):
            rejects.append(f"one-way {gap:.1f}s:키·아크 {e['n_good_d']}/{e['n_vis_d']}")
            info["h_reject"] = "; ".join(rejects)
            continue
        if (Hx2 := take("one-way", Hx)) is not None:
            info["h_gap_s"] = round(float(gap), 2)
            return Hx2, info
    info["h_source"] = "none"
    return None, info


def _multi_view(look, v, t: float, frame: np.ndarray, spec, uv, mask, orb, matcher, info: dict, span: float = 120.0,
                n_src: int = 30, min_inliers: int = 60, agree_m: float = 0.2, min_votes: int = 2, min_sep: float = 2.0,
                sample_ok=None, accept=None):
    """슛 프레임을 추적이 잘 된 다른 화면들(앞뒤 span 초 안, 서로 min_sep 초 이상 떨어진 n_src 장 + 사람 캘리브레이션 화면)과
    직접 특징점으로 맞춘다. 중계 카메라는 한 자리에서 돌고 당기기만 하므로 두 화면 사이는 관중석까지 통째로 하나의 화면 변환이다.
    서로 다른 시각의 화면 min_votes 장 이상에서 옮겨 온 H 가 발 자리에서 한 후보의 agree_m 안에 모일 때만 쓴다
    ("multi-view"). 모인 것끼리 가장 먼 거리(h_agree_m, 최대 2×agree_m)만큼 라인 근처 기준을 넓힌다(_judge). 따로따로 맞춘 것이 같은 답을 내야 하므로 한 화면과 잘못 맞은 경우는 걸러진다.
    (실제 B-LAB: 스코어버그 근처 장면에서 20~80초씩 정상 샘플이 없어 앞뒤 8초 이어 오기로는 6건을 못 살렸다)"""
    times, Hs, st = look.track["times"], look.track["H"], look.track["status"].astype(str)
    fin = np.all(np.isfinite(Hs.reshape(len(Hs), -1)), axis=1)
    good = fin & np.isin(st, _VERIFIED)
    near_idx = [int(i) for i in np.flatnonzero(good & (np.abs(times - t) <= span)) if sample_ok is None or sample_ok(int(i))]
    near_idx.sort(key=lambda i: abs(times[i] - t))
    picks: list[int] = []
    for i in near_idx:
        if len(picks) >= n_src:
            break
        if all(abs(times[i] - times[j]) >= min_sep for j in picks):
            picks.append(i)
    picks += [int(i) for i in np.flatnonzero(fin & (st == "calib")) if int(i) not in picks]
    if not picks:
        return None, info
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    A0 = abs(HG.key_area(Hs[picks[0]], spec)) or 1.0
    cands = []  # (시각, 맞은 점, H, 발 자리 코트 좌표)
    for i in picks:
        try:
            g = cv2.cvtColor(look.undistort(v.frame_at(float(times[i]))), cv2.COLOR_BGR2GRAY)
        except ValueError:
            continue
        F, n = HG.frame_to_frame(g, gray, orb, matcher, mask=mask, return_inliers=True)
        if F is None or n < min_inliers:
            continue
        Hc = F @ Hs[i]
        Hc = Hc / Hc[2, 2]
        A = HG.key_area(Hc, spec)
        if not np.isfinite(A) or abs(A) < 0.1 * A0 or A * HG.key_area(Hs[i], spec) <= 0:
            continue  # 코트가 쪼그라들거나 뒤집힌 변환
        p = np.array(HG.image_to_court(Hc, *uv)) if uv is not None else HG.project(Hc, [[14.0, 7.5]])[0]
        cands.append((float(times[i]), n, Hc, p))
    info["h_votes"] = 0
    if len(cands) < min_votes:
        return None, info
    best = None
    for c in cands:
        grp = [d for d in cands if np.linalg.norm(d[3] - c[3]) <= agree_m]
        ts = sorted({round(d[0], 1) for d in grp})
        distinct = sum(1 for k, x in enumerate(ts) if k == 0 or x - ts[k - 1] >= min_sep - 1e-6)
        key = (distinct, sum(d[1] for d in grp))
        if best is None or key > best[0]:
            best = (key, grp)
    (votes, _), grp = best
    info["h_votes"] = votes
    if votes < min_votes:
        return None, info
    w = np.array([d[1] for d in grp], float)
    Hm = sum(wi * d[2] for wi, d in zip(w, grp)) / w.sum()
    Hm = Hm / Hm[2, 2]
    P = np.stack([d[3] for d in grp])
    spread = float(np.max(np.linalg.norm(P[:, None] - P[None], axis=2)))  # 같은 답을 낸 화면끼리 가장 먼 거리 (최대 2×agree_m)
    info["h_agree_m"] = round(spread, 3)
    info["h_gap_s"] = round(float(min(abs(d[0] - t) for d in grp)), 2)
    if accept is not None:
        Hx = accept("multi-view", Hm)
        if Hx is None:
            info["h_source"] = "none"
            return None, info
        return Hx, info
    info["h_source"] = "multi-view"
    return Hm, info


def _judge(look, v, t: float, u_raw: float, v_raw: float, spec, side=None, window: float = 8.0, max_cam_px: float = 0.0,
           off_court_m: float = 1.0, one_way_m_per_s: float = 0.15, one_way_s: float = 3.0, foot: str = "mid"):
    """원본 화면 발 위치 하나를 판정 (shot·rejudge 공용). 반환: (ShotCall 또는 None, H 정보, 편 화면 좌표).
    foot: "mid" = 두 발 가운데를 찍음 / "toe" = 라인 쪽 발끝을 찍음."""
    u, vv = look.to_canvas(u_raw, v_raw)
    if v is not None:
        H, info = _court_at_shot(look, v, t, spec, uv=(u, vv), window=window, max_cam_px=max_cam_px,
                                 off_court_m=off_court_m, side=side, one_way_s=one_way_s)
    else:
        H = look.at(t)
        info = {"h_source": "track" if H is not None else "none", "h_gap_s": "", "h_agree_m": "", "h_votes": ""}
    if H is None:
        return None, info, (u, vv)
    frame = look.undistort(v.frame_at(t)) if v is not None else None
    call = HG.classify_click(H, u, vv, spec, side=side, frame=frame, ignore=look.ignore, foot=foot)
    src = str(info.get("h_source", ""))
    extra = 0.0
    if info.get("h_agree_m") not in ("", None) and src in ("two-way", "multi-view"):
        extra = float(info["h_agree_m"])  # 두 길이 발 자리에서 어긋난 만큼 위치가 흔들릴 수 있다
    elif src == "one-way" and info.get("h_gap_s") not in ("", None):
        extra = one_way_m_per_s * float(info["h_gap_s"])  # 한쪽 길로 이어 온 시간만큼 화면 이동 오차가 쌓일 수 있다
    if extra > 0:
        call.margin_sigma = float(np.hypot(call.margin_sigma, extra))
        call.near_line = call.near_line or abs(call.margin) < max(0.3, 2.0 * call.margin_sigma)
    return call, info, (u, vv)


def cmd_cam_check(a):
    """추적 결과(npz)의 H 마다 '캘리브레이션 카메라 자리에서 돌리기·당기기로 흉내 낸 차이(px)' 를 재서, 상태별 분포와
    기준(--max-cam-px)을 넘는 구간을 출력한다. 카메라 자리 검사 전에 만든 npz 도 된다 (그때는 --video 로 화면 크기를 앎)."""
    spec = _spec(a.spec)
    look = _CourtLookup(None, a.track)
    tr = look.track
    v = Video(a.video) if a.video else None
    if v is None and "frame_shape" not in tr.files and look.lens is None:
        sys.exit("화면 크기를 알 수 없습니다: --video 를 주세요.")
    shape = look.shape(v)
    cams = look.cams(spec, shape)
    if not cams:
        sys.exit("카메라 자리를 못 풀었습니다 (calib 샘플이 없거나 실제 카메라로 풀리지 않음).")
    _print_cams(cams)
    times, Hs, st = tr["times"], tr["H"], tr["status"].astype(str)
    if "cam_px" in tr.files and "cam_C" in tr.files:
        cam_px = np.asarray(tr["cam_px"], float)
    else:
        cam_px = np.array([look.cam_px(H, spec, shape) if np.all(np.isfinite(H)) else np.nan for H in Hs])
    _print_cam_stats(st, cam_px, a.max_cam_px)
    over = np.isfinite(cam_px) & (cam_px > a.max_cam_px)
    spans, k = [], 0
    idx = np.flatnonzero(np.isfinite(cam_px))
    while k < len(idx):
        if not over[idx[k]]:
            k += 1
            continue
        j = k
        while j + 1 < len(idx) and over[idx[j + 1]]:
            j += 1
        seg = idx[k:j + 1]
        spans.append(seg)
        k = j + 1
    print(f"{a.max_cam_px:g}px 넘는 구간 {len(spans)}개" + (" (앞 40개)" if len(spans) > 40 else ""))
    for seg in spans[:40]:
        kinds = {}
        for i in seg:
            kinds[st[i]] = kinds.get(st[i], 0) + 1
        print(f"  {times[seg[0]]:.1f}~{times[seg[-1]]:.1f}s  {len(seg)}개 {kinds}  카메라 차이 "
              f"{np.nanmin(cam_px[seg]):.0f}~{np.nanmax(cam_px[seg]):.0f}px")
    if a.out:
        _write_csv(a.out, [{"t_sec": round(float(times[i]), 3), "status": st[i],
                            "cam_px": "" if not np.isfinite(cam_px[i]) else round(float(cam_px[i]), 2)}
                           for i in range(len(times))])
        print(f"저장: {a.out}")


def _basket_side(H: np.ndarray, shape, spec) -> str | None:
    """화면에 보이는 골대 쪽: 림이나 자유투 라인 가운데가 화면 안에 있는 쪽이 하나뿐이면 그쪽, 아니면 None."""
    h, w = shape[:2]
    mid = H @ np.array([spec.length / 2, spec.width / 2, 1.0])
    seen = []
    for side in ("left", "right"):
        rx, ry = spec.rim(side)
        fx = spec.key_length if side == "left" else spec.length - spec.key_length
        for x, y in ((rx, ry), (fx, ry)):
            q = H @ np.array([x, y, 1.0])
            if q[2] * mid[2] <= 0:
                continue
            u, v = q[0] / q[2], q[1] / q[2]
            if 0 <= u < w and 0 <= v < h:
                seen.append(side)
                break
    return seen[0] if len(seen) == 1 else None


class _FrameFitter:
    """화면 하나의 렌즈 휨 k1 과 코트 H 를 기준 캘리브레이션 화면들에서 옮겨 와 맞춘다 (frame-fit·judge-shots 공용).

    기준 화면과 대상 화면을 각자의 k1 로 편 뒤 특징점으로 화면 변환 F 를 구해 H = F × 기준 H 로 옮기고 흰 선에 다시 맞춘다.
    대상 화면의 k1 을 바꿔 가며 기준 화면마다 후보를 만든다.

    고르기: 일치율만으로는 맞는 H 와 틀린 H 가 갈리지 않는다 (실제 KBA D201: 틀린 H 가 0.77~0.87, 맞는 H 가 0.75~0.89).
    틀린 H 는 특징점이 한 기준 화면에서 엉뚱하게 이어져 생기므로, 서로 다른 기준 화면에서 출발한 후보들이 같은 코트 자리로
    모이는지(court_gap_m 이 agree_m 안) 본다. 같은 자리로 모인 기준 화면 수(votes)가 가장 많은 무리에서 일치율로 고른다."""

    def __init__(self, raw_v, calibs, spec, base_lens, graphics_raw, k_min=-0.40, k_max=0.0, k_step=0.02, wide_px=24,
                 agree_m=0.3, min_score=0.65, per_anchor=4):
        from .lens import Lens, canvas_ignore

        self.spec, self.graphics_raw, self.wide_px = spec, graphics_raw, int(wide_px)
        self.w, self.h = raw_v.width, raw_v.height
        self.ks = [round(float(k), 4) for k in np.arange(k_min, k_max + 1e-9, k_step)]
        self.agree_m, self.min_score, self.per_anchor = float(agree_m), float(min_score), int(per_anchor)
        self._lenses: dict = {}
        self._ign: dict = {}
        self.orb = HG.make_orb()
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.anchors = []
        paints, woods = [], []
        for c in calibs:
            H, d = _load_calib(c)
            if d.get("t_sec") is None:
                sys.exit(f"{c} 에 t_sec 가 없습니다")
            dl = d.get("lens") or {}
            la = (Lens(float(dl["k1"]), int(dl["width"]), int(dl["height"]), int(dl.get("pad", -1)))
                  if dl and abs(float(dl.get("k1", 0.0))) > 1e-9 else None)
            raw_a = _anchor_frame(raw_v, d, c)
            if la is None and base_lens is not None and not base_lens.is_identity:
                H, _ = _calib_on_canvas(H, d, raw_a, base_lens, spec, canvas_ignore(base_lens, graphics_raw))
                la = base_lens
            img_a = la.undistort(raw_a) if la is not None else raw_a
            ign_a = canvas_ignore(la, graphics_raw) if la is not None else graphics_raw
            kp, des = self._feats(img_a, ign_a)
            self.anchors.append((Path(c).stem, H, kp, des, _basket_side(H, img_a.shape, spec)))
            cols = HG.key_paint_colors(img_a, H, spec, ignore=ign_a)
            if cols is not None:
                paints.append(cols[0])
                woods.append(cols[1])
        # 칠해진 키 색 (기준 화면들의 중앙값): 흰 선 정합이 모두 같은 쪽으로 끌려간 틀린 H 를 키 바닥색으로 확인
        self.key_colors = (np.median(paints, axis=0), np.median(woods, axis=0)) if paints else None
        if self.key_colors is not None:
            print(f"키 페인트색 Lab {np.round(self.key_colors[0]).astype(int).tolist()}, 바닥색 "
                  f"{np.round(self.key_colors[1]).astype(int).tolist()} (기준 화면 {len(paints)}장)")
        kr = {"left": "왼쪽", "right": "오른쪽", None: "양쪽/모름"}
        print("기준 화면: " + ", ".join(f"{n}({kr[sd]})" for n, _, _, _, sd in self.anchors))

    def lens_of(self, k):
        from .lens import Lens

        if k not in self._lenses:
            self._lenses[k] = Lens(k, self.w, self.h)
        return self._lenses[k]

    def ignore_of(self, k):
        from .lens import canvas_ignore

        if k not in self._ign:
            self._ign[k] = canvas_ignore(self.lens_of(k), self.graphics_raw)
        return self._ign[k]

    def _feats(self, img, ign):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        m = None if ign is None else np.where(cv2.dilate(ign.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0, 0, 255).astype(np.uint8)
        return self.orb.detectAndCompute(g, m)

    def candidates(self, raw, side: str | None = None) -> list[dict]:
        """k1 × 기준 화면마다 후보 하나씩: {k, anchor, H, score, sup, ok, inliers}.
        side(공격 골대)를 주면 다른 쪽 골대만 보이는 기준 화면은 쓰지 않는다 (관중석이 비슷한 반대쪽 골대로 이어지는 착각을 막고
        시간도 절반). 골대 쪽을 모르는 기준 화면(양쪽이 다 보이거나 안 보임)은 쓴다."""
        out = []
        anchors = [a for a in self.anchors if side is None or a[4] is None or a[4] == side]
        for k in self.ks:
            lt = self.lens_of(k)
            img = lt.undistort(raw)
            ign = self.ignore_of(k)
            kp2, d2 = self._feats(img, ign)
            if d2 is None or len(kp2) < 40:
                continue
            prep = HG.LinePrep(img, ign)  # 기준 화면이 여럿이어도 이 k1 로 편 화면의 흰 선 준비는 한 번만
            for name, Ha, kp1, d1, _ in anchors:
                if d1 is None:
                    continue
                m = self.matcher.match(d1, d2)
                if len(m) < 40:
                    continue
                p1 = np.float32([kp1[x.queryIdx].pt for x in m])
                p2 = np.float32([kp2[x.trainIdx].pt for x in m])
                F, inl = cv2.findHomography(p1, p2, HG.ROBUST, 3.0)
                if F is None or inl is None or int(inl.sum()) < 40:
                    continue
                Hr, sc, sup = HG.refine_best(img, F @ Ha, self.spec, ignore=ign, rounds=6, wide_px=self.wide_px, prep=prep)
                out.append({"k": k, "anchor": name, "H": Hr, "score": float(sc), "sup": tuple(sup),
                            "ok": bool(HG.support_ok(sup)), "inliers": int(inl.sum())})
        return out

    def key_fit(self, raw, cand: dict):
        """후보 H 로 본 칠해진 키 맞음 정도 (HG.key_paint_fit). 페인트 없는 코트·키가 안 보이면 None."""
        if self.key_colors is None:
            return None
        k = cand["k"]
        return HG.key_paint_fit(self.lens_of(k).undistort(raw), cand["H"], self.key_colors, self.spec,
                                ignore=self.ignore_of(k))[0]

    def gap(self, a: dict, b: dict) -> float:
        from .lens import court_gap_m

        return court_gap_m(a["H"], self.lens_of(a["k"]), b["H"], self.lens_of(b["k"]), (self.h, self.w), self.spec)

    def foot_gap(self, a: dict, b: dict, u: float, v: float) -> float:
        """원본 화면 한 점(u, v; 발)을 두 후보가 코트의 몇 m 다른 곳으로 보는지. court_gap_m(화면 전체 격자점 중앙값)은
        먼 코너만 한 줄 밀린 H 를 못 가른다 (실제 D201 2153.5: 발 자리 0.4m 차이, 중앙값은 0.3m 안)."""
        pa = self.lens_of(a["k"]).undistort_pts([[u, v]])[0]
        pb = self.lens_of(b["k"]).undistort_pts([[u, v]])[0]
        xa, ya = HG.image_to_court(a["H"], float(pa[0]), float(pa[1]))
        xb, yb = HG.image_to_court(b["H"], float(pb[0]), float(pb[1]))
        return float(np.hypot(xa - xb, ya - yb))

    def choose(self, raw, cands: list[dict]):
        """(고른 후보 또는 None, 정보 dict, 같은 무리 후보들 — 기준 화면마다 가장 좋은 것)."""
        info = {"votes": 0, "routes": 0, "rival_score": "", "rival_votes": "", "rival_gap_m": "", "key_fit": "",
                "rival_key_fit": ""}
        if not cands:
            return None, info, []
        pool = [c for c in cands if c["ok"] and c["score"] >= self.min_score] or cands
        by_anchor: dict = {}
        for c in sorted(pool, key=lambda c: -c["score"]):
            by_anchor.setdefault(c["anchor"], []).append(c)
        pool = [c for lst in by_anchor.values() for c in lst[: self.per_anchor]]
        n = len(pool)
        agree = np.eye(n, dtype=bool)
        gaps = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                g = max(self.gap(pool[i], pool[j]), self.gap(pool[j], pool[i]))
                gaps[i, j] = gaps[j, i] = g
                agree[i, j] = agree[j, i] = g <= self.agree_m
        votes = [len({pool[j]["anchor"] for j in range(n) if agree[i, j]}) for i in range(n)]
        top_v = max(votes)
        group = [i for i in range(n) if votes[i] == top_v]
        # 일치율(±4px 안 비율)은 맞는 k1 근처에서 1.0 에 붙으므로, 가장 좋은 것에서 0.02 안의 후보들은 흰 선 가운데까지
        # 평균 거리(line_residual)가 가장 작은 것으로 고른다 (lens-fit 과 같은 기준)
        top = max((pool[i]["ok"], pool[i]["score"]) for i in group)
        near = [i for i in group if pool[i]["ok"] == top[0] and pool[i]["score"] >= top[1] - 0.02]
        res, preps = [], {}
        for i in near:
            k = pool[i]["k"]
            if k not in preps:
                preps[k] = HG.LinePrep(self.lens_of(k).undistort(raw), self.ignore_of(k))
            res.append(HG.line_residual(None, pool[i]["H"], self.spec, prep=preps[k])[0])
        bi = near[int(np.argmin(res))]
        members: dict = {}
        for j in range(n):
            if agree[bi, j] and (pool[j]["anchor"] not in members or pool[j]["score"] > members[pool[j]["anchor"]]["score"]):
                members[pool[j]["anchor"]] = pool[j]
        kf = self.key_fit(raw, pool[bi])
        info.update(votes=votes[bi], routes=len(by_anchor), key_fit="" if kf is None else round(kf, 3))
        rivals = [j for j in range(n) if not agree[bi, j]]
        if rivals:
            r = max(rivals, key=lambda j: (votes[j], pool[j]["score"]))
            rk = self.key_fit(raw, pool[r])
            info.update(rival_score=round(pool[r]["score"], 3), rival_votes=votes[r], rival_gap_m=round(float(gaps[bi, r]), 2),
                        rival_key_fit="" if rk is None else round(rk, 3))
        return pool[bi], info, list(members.values())

    def carry(self, raw_from, raw_to, cand: dict, refine: bool = True, max_move_m: float = 0.5) -> dict | None:
        """raw_from 화면에서 맞춘 후보를 바로 옆 시각 raw_to 화면으로 옮긴다 (같은 k1 로 편 두 화면 사이 특징점 변환).
        refine 이면 raw_to 의 흰 선에 다시 맞추되, 다시 맞추며 코트가 max_move_m 넘게 옮겨지면 옮긴 그대로 둔다.
        두 화면이 이어지지 않으면(화면 전환) None."""
        k = cand["k"]
        lt = self.lens_of(k)
        ign = self.ignore_of(k)
        c0, c1 = lt.undistort(raw_from), lt.undistort(raw_to)
        mask = None if ign is None else np.where(cv2.dilate(ign.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0, 0, 255).astype(np.uint8)
        M = HG.pair_motion(cv2.cvtColor(c0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY), orb=self.orb,
                           matcher=self.matcher, mask=mask)
        if M is None:
            return None
        H1 = M @ cand["H"]
        H1 = H1 / H1[2, 2]
        out = dict(cand, H=H1)
        if refine:
            Hr, sc, sup = HG.refine_best(c1, H1, self.spec, ignore=ign, rounds=4, wide_px=self.wide_px)
            from .lens import court_gap_m

            if court_gap_m(H1, lt, Hr, lt, (self.h, self.w), self.spec) <= max_move_m:
                out.update(H=Hr, score=float(sc), sup=tuple(sup), ok=bool(HG.support_ok(sup)))
            else:
                _, sc, sup = HG.refine_homography(c1, H1, self.spec, iterations=0, ignore=ign, return_support=True)
                out.update(score=float(sc), sup=tuple(sup), ok=bool(HG.support_ok(sup)))
        return out

    def save(self, out_dir: Path, stem: str, raw, t: float, best: dict, info: dict, extra: dict | None = None):
        lt = self.lens_of(best["k"])
        (out_dir / f"{stem}.json").write_text(json.dumps({
            "spec": self.spec.name, "t_sec": float(t), "H_court_to_image": best["H"].tolist(), "lens": lt.as_dict(),
            "line_score": round(best["score"], 4), "support": list(best["sup"]), "made_by": "frame-fit",
            "anchor": best["anchor"], "votes": info["votes"], "routes": info["routes"], **(extra or {})},
            ensure_ascii=False, indent=1), encoding="utf-8")


def cmd_frame_fit(a):
    """화면마다 렌즈 휨 k1 을 따로 찾아 그 화면의 코트 H 를 맞춘다 (줌 렌즈는 줌에 따라 휨이 달라진다).

    기준 캘리브레이션 화면(--calib)과 대상 화면을 각자의 k1 로 편 뒤 특징점으로 화면 변환 F 를 구해 H = F × 기준 H 로
    옮기고, 흰 선에 다시 맞춘다. 대상 화면의 k1 을 --k-min~--k-max 에서 바꿔 가며 기준 화면마다 후보를 만들고, 서로 다른
    기준 화면에서 같은 코트 자리로 모인 무리(votes)가 가장 큰 것에서 일치율로 고른다 (_FrameFitter).
    (실제 KBA D201: k1 -0.26 하나로 편 화면끼리는 줌이 다른 24 화면 모두 특징점 500~850개인데 일치율 0.06~0.69 로 틀렸다)
    결과는 --out-dir 에 화면마다 캘리브레이션 JSON(그 화면의 lens 포함)과 겹친 그림으로 저장. track-court --calib 에 그대로
    넣으면 추적 렌즈의 편 화면으로 옮겨 앵커로 쓴다."""
    spec = _spec(a.spec)
    raw_v = Video(a.video)
    graphics_raw = _graphics_raw(raw_v, 0.0, raw_v.duration or 600.0, a.graphics_box, auto=not a.no_graphics_mask)
    from .lens import Lens

    ff = _FrameFitter(raw_v, a.calib, spec, Lens.load(a.lens) if a.lens else None, graphics_raw, a.k_min, a.k_max,
                      a.k_step, a.wide_px, agree_m=a.agree_m, min_score=a.min_score)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in a.t:
        raw = raw_v.frame_at(float(t))
        cands = ff.candidates(raw, side=a.side)
        best, info, members = ff.choose(raw, cands)
        if best is None:
            print(f"{t:.2f}s: 기준 화면과 못 맞춤")
            rows.append({"t_sec": t, "k1": "", "line_score": "", "support": "", "anchor": "", "inliers": "", "votes": 0,
                         "routes": 0})
            continue
        curve: dict = {}
        for c in cands:
            curve[c["k"]] = max(curve.get(c["k"], 0.0), c["score"])
        sup = best["sup"]
        rows.append({"t_sec": t, "k1": best["k"], "line_score": round(best["score"], 3), "support": "/".join(map(str, sup)),
                     "anchor": best["anchor"], "inliers": best["inliers"], **info,
                     "agree_anchors": " ".join(sorted(m["anchor"] for m in members))})
        print(f"{t:.2f}s: k1 {best['k']:+.3f} 일치율 {best['score']:.3f} 줄 {sup[1]}/{sup[0]} 엇갈림 {sup[2]} "
              f"(기준 {best['anchor']}, 특징점 {best['inliers']}) 같은 자리 기준 화면 {info['votes']}/{info['routes']}"
              + (f" 키 색 {info['key_fit']}" if info["key_fit"] != "" else "")
              + (f", 다른 자리 최고 {info['rival_score']}({info['rival_votes']}표, {info['rival_gap_m']}m, 키 색 {info['rival_key_fit']})"
                 if info["rival_score"] != "" else "")
              + "  " + " ".join(f"{kk:+.2f}:{ss:.2f}" for kk, ss in sorted(curve.items())))
        stem = f"frame_{t:.2f}".replace(".", "_")
        ff.save(out_dir, stem, raw, t, best, info)
        img = ff.lens_of(best["k"]).undistort(raw)
        HG.draw_court(img, best["H"], spec, (0, 255, 255), 2)
        cv2.imwrite(str(out_dir / f"{stem}.jpg"), img)
    _write_csv(str(out_dir / "frame_fit.csv"), rows)
    print(f"저장: {out_dir} (화면마다 JSON·그림, frame_fit.csv)")


def _shot_key(r: dict, calib_only: bool = False) -> str:
    try:
        return f"{float(r['t_sec']):.2f}|{float(r['u']):.1f}|{float(r['v']):.1f}"
    except (KeyError, TypeError, ValueError):
        pass
    if calib_only and str(r.get("zone", "")).upper() != "FT":  # 발 없이 그 화면 코트 맞춤만 (auto-foot --calib-dir 용)
        try:
            return f"{float(r['t_sec']):.2f}|-|-"
        except (KeyError, TypeError, ValueError):
            return ""
    return ""


_FF_KEYS = ("ff_k1", "ff_score", "ff_support", "ff_anchor", "ff_votes", "ff_routes", "ff_agree_anchors", "ff_rival_score",
            "ff_rival_votes", "ff_rival_gap_m", "ff_margin_lo", "ff_margin_hi", "ff_split", "ff_near_s", "ff_own_votes",
            "ff_own_gap_m", "ff_key_fit", "ff_rival_key_fit", "ff_near_why", "ff_own_score", "ff_near_agree", "ff_near_foot_m",
            "ff_near_score")


def _near_consensus(ff, raw_v, raw, t: float, side, own: dict, near_s: float, step: float, min_votes: int, gain: float,
                    agree_m: float, need: int, foot=None, foot_m: float = 0.15):
    """슛 화면 자체 결과(own)의 일치율이 낮을 때: 옆 화면들(가까운 것부터)에서 맞춘 H 중 그 화면에서 같은 자리 기준 화면이
    min_votes 이상이고 일치율이 own 보다 gain 이상 높은 것을 슛 화면으로 옮겨 오고(특징점 화면 변환, 흰 선에 다시 맞추며
    agree_m 넘게 옮겨지면 옮긴 그대로), 서로 다른 시각 need 개가 슛 화면에서 같은 자리(agree_m 안)로 모이면 가장 가까운 시각의
    것을 돌려준다: (옮긴 후보, 그 화면 정보, 옮긴 무리, 시각 차, 모인 수) 또는 None. foot(원본 화면 발 u, v)를 주면 발 자리도
    foot_m 안이어야 같은 자리로 센다.
    실제 KBA D201 2153.5: 슛 화면은 일치율 0.70 인데 기준 화면 6/6 이 먼 코너를 한 줄(약 17px) 밀린 같은 자리로 모아 3점이
    2점이 됐고, 0.5초 앞뒤 화면은 0.89·0.86 이었다. 화면 하나의 흐림·가림은 투표로 못 거르므로 시각이 다른 화면끼리 맞춰 본다."""
    got = []
    for dt in _near_offsets(near_s, step):
        if t + dt < 0:
            continue
        raw2 = raw_v.frame_at(t + dt)
        b2, i2, m2 = ff.choose(raw2, ff.candidates(raw2, side=side))
        if b2 is None or i2["votes"] < min_votes or b2["score"] < own["score"] + gain:
            continue
        cb = ff.carry(raw2, raw, b2, max_move_m=agree_m)
        if cb is None:
            continue
        got.append((dt, cb, i2, m2, raw2))
        def same(x, y):
            return (max(ff.gap(x, y), ff.gap(y, x)) <= agree_m
                    and (foot is None or ff.foot_gap(x, y, foot[0], foot[1]) <= foot_m))

        for g in got:
            n = sum(1 for h in got if h is g or same(g[1], h[1]))
            if n >= need:
                dt0, cb0, i0, m0, raw0 = g
                cm = [c for c in (ff.carry(raw0, raw, m, refine=False) for m in m0) if c is not None]
                return cb0, i0, cm, dt0, n
    return None


def _near_offsets(near_s: float, step: float) -> list[float]:
    """슛 시각 옆 화면을 가까운 것부터: -step, +step, -2step, +2step ... (±near_s 까지)."""
    out, d = [], step
    while d <= near_s + 1e-9:
        out += [-round(d, 3), round(d, 3)]
        d += step
    return out


_SPEC_FREE = {"three_radius", "three_corner_from_sideline", "rim_from_baseline"}  # 3점 줄을 빼고 H 를 다시 맞춘 뒤 잴 값
_SPEC_FREE_SKIP = ("L_three", "R_three", "L_nc", "R_nc")  # 그때 H 맞추기에서 뺄 줄 (노차지 반원은 림 자리를 정하므로)
_SPEC_PARAM_ELEMENTS = {  # 규격 값 → 그 값이 위치를 정하는 줄 (_line_elements 이름 끝)
    "three_radius": ("_arc",),
    "three_corner_from_sideline": ("_corner_a", "_corner_b", "_arc"),
    "rim_from_baseline": ("_arc", "_nc"),
    "key_width": ("_key_a", "_key_b"),
    "key_length": ("_ft", "_ftc"),
    "ft_circle_radius": ("_ftc",),
}
_ELEMENT_GROUPS = (("베이스라인", ("baseline_L", "baseline_R")), ("사이드라인", ("side_far", "side_near")),
                   ("하프라인", ("halfcourt",)), ("키 변", ("_key_a", "_key_b")), ("자유투 라인", ("_ft",)),
                   ("자유투 원", ("_ftc",)), ("노차지", ("_nc",)), ("코너", ("_corner_a", "_corner_b")), ("아크", ("_arc",)))


def _line_center_dist(H, prep, pts, cap: int, min_pts: int = 10):
    """코트 점들을 H 로 그렸을 때 흰 선 가운데(점 주변 ±cap 안 흰 픽셀 무게중심)까지 거리 px (없으면 cap). 보이는 점이
    min_pts 보다 적으면 None. 선이 두꺼워도 가운데를 가른다."""
    uv = HG.project(H, pts)
    ok = HG._visible(uv, prep.w, prep.h, prep.ignore, border=2)
    if ok.sum() < min_pts:
        return None
    ok &= HG._visible(uv, prep.w, prep.h, None, border=cap + 1)
    ui = np.round(uv[ok]).astype(int)
    cnt, sx, sy = prep.sums(cap)
    c = cnt[ui[:, 1], ui[:, 0]]
    has = c >= 2
    dist = np.full(len(ui), float(cap))
    cx, cy = sx[ui[has, 1], ui[has, 0]] / c[has], sy[ui[has, 1], ui[has, 0]] / c[has]
    dist[has] = np.minimum(np.hypot(cx - uv[ok][has, 0], cy - uv[ok][has, 1]), cap)
    return dist


def _element_report(H, prep, spec, cap: int) -> str:
    """줄 묶음별 흰 선 가운데까지 평균 거리 px (H 가 어느 줄에 맞고 어느 줄에서 어긋났는지)."""
    els = HG._line_elements(dataclasses.replace(spec, hidden=(), skip=()))
    out = []
    for label, ends in _ELEMENT_GROUPS:
        pts = [p for k, p in els if k.endswith(ends) or k in ends]
        if not pts:
            continue
        d = _line_center_dist(H, prep, np.concatenate(pts), cap)
        if d is not None:
            out.append(f"{label} {np.mean(d):.1f}")
    return ", ".join(out)


def _rim_rescale(img, H, spec, prep):
    """화면에 보이는 골대의 림을 중심으로 코트 크기(x·y 따로)를 바꿔 가며 다시 맞춘 H (HG.rescale_refit). 골대가 둘 다/하나도
    안 보이면 두 림 다 해 보고 일치율이 높은 쪽. (H, 일치율, (x 배율, y 배율))"""
    side = _basket_side(H, img.shape, spec)
    best = None
    for sd in ((side,) if side else ("left", "right")):
        r = HG.rescale_refit(img, H, spec, spec.rim(sd), prep=prep)
        if best is None or r[1] > best[1]:
            best = r
    return best


def cmd_spec_fit(a):
    """캘리브레이션 화면들에서 칠해진 라인에 가장 잘 맞는 규격 값(3점 아크 반지름 등)을 잰다.

    체육관마다 칠한 라인이 규격 JSON 과 다를 수 있다 (실제 KBA D201 연세대: 규격 JSON 은 3점 7.15m 였는데 칠한 아크는 6.75m —
    라인 근처 3점 4개가 2점으로 나왔다). 값마다 그 값이 정하는 줄(아크·코너 직선·키 변·자유투 라인)만 캘리브레이션 H 로
    화면에 그려, 흰 선 가운데(점 주변 ±--cap-px 안 흰 픽셀 무게중심)까지 평균 거리가 가장 작은 값을 고른다. --refine 이면 값마다 H 를 그 규격으로 다시 맞춘
    뒤 잰다. 3점 줄 값(반지름·코너 거리·림 위치)은 기본으로 H 를 3점 줄을 뺀 나머지 줄(키·자유투 라인·베이스라인·사이드라인,
    규격의 ft_circles 면 자유투 반원)로 다시 맞춘 뒤 잰다 — 캘리브레이션 H 가 틀린 아크 규격으로 맞춰져 있으면 H 가 그 아크에
    맞게 늘어나 있어서, 그 H 로 재면 늘 그 값이 맞아 보인다 (실제 D201: 7.15m 로 맞춘 앵커 H 10개 중 8개가 7.15 를 가리킴,
    자유투 원은 1.9~2.07m 로 늘어나 있었다). 그렇게 늘어난 H 는 3점 줄을 빼고 그냥 다시 맞추면 키·자유투 라인이 정합 창 밖이라
    제자리에 멈추므로, 보이는 골대의 림을 중심으로 크기를 0.90~1.10배 바꿔 가며 출발해 가장 잘 맞는 것을 쓴다 (HG.rescale_refit).
    --keep-h 면 H 그대로.
    --out 을 주면 가장 잘 맞는 값으로 고친 규격 JSON 을 쓴다 (hidden 은 옛 값 기준이므로 hidden-lines 로 다시 찾을 것).
    --calib-out 폴더를 주면 캘리브레이션 H 를 고친 규격으로 (같은 크기 찾기로) 다시 맞춰 같은 파일 이름으로 쓴다 — 옛 규격으로
    맞춘 앵커를 frame-fit·judge-shots 에 그대로 쓰지 말 것."""
    from .lens import Lens, canvas_ignore

    spec = _spec(a.spec)
    raw_v = Video(a.video)
    graphics_raw = _graphics_raw(raw_v, 0.0, raw_v.duration or 600.0, a.graphics_box, auto=not a.no_graphics_mask)
    base_lens = Lens.load(a.lens) if a.lens else None
    params = []
    for p in a.param:
        try:
            name, rng = p.split("=", 1)
            lo, hi, step = (float(x) for x in rng.split(":"))
        except ValueError:
            sys.exit(f"--param 형식: 이름=시작:끝:간격 ({p})")
        if name not in _SPEC_PARAM_ELEMENTS:
            sys.exit(f"--param {name}: 쓸 수 있는 것 {sorted(_SPEC_PARAM_ELEMENTS)}")
        params.append((name, [round(float(x), 4) for x in np.arange(lo, hi + 1e-9, step)]))
    views, metas = [], []
    for c in a.calib:
        H, d = _load_calib(c)
        if d.get("t_sec") is None:
            sys.exit(f"{c} 에 t_sec 가 없습니다")
        raw = _anchor_frame(raw_v, d, c)
        dl = d.get("lens") or {}
        la = (Lens(float(dl["k1"]), int(dl["width"]), int(dl["height"]), int(dl.get("pad", -1)))
              if dl and abs(float(dl.get("k1", 0.0))) > 1e-9 else None)
        if la is None and base_lens is not None and not base_lens.is_identity:
            H, _ = _calib_on_canvas(H, d, raw, base_lens, spec, canvas_ignore(base_lens, graphics_raw))
            la = base_lens
        img = la.undistort(raw) if la is not None else raw
        ign = canvas_ignore(la, graphics_raw) if la is not None else graphics_raw
        views.append((Path(c).stem, img, H, HG.LinePrep(img, ign)))
        metas.append((c, d, la))
    best_vals = {}
    cap = int(a.cap_px)
    free_views = None
    if not a.keep_h and not a.refine and any(n in _SPEC_FREE for n, _ in params):
        sk = dataclasses.replace(spec, skip=tuple(spec.skip) + _SPEC_FREE_SKIP)
        free_views = []
        for vname, img, H, prep in views:
            s0 = HG.refine_homography(img, H, sk, iterations=0, prep=prep)[1]
            Hf, sf, scale = _rim_rescale(img, H, sk, prep)
            free_views.append((vname, img, Hf, prep))
            print(f"{vname}: 3점 줄을 빼고 H 다시 맞춤 (나머지 줄 일치율 {s0:.3f} → {sf:.3f}, 림 중심 크기 x {scale[0]:.2f}·y {scale[1]:.2f}배에서 "
                  f"출발, 코트 {HG.court_shift_m(H, Hf, img.shape, spec):.2f}m 옮겨짐)")
            print(f"    줄별 px 전: {_element_report(H, prep, spec, cap)}")
            print(f"    줄별 px 후: {_element_report(Hf, prep, spec, cap)}")

    def measure(sv, ends, use_views):
        """규격 sv 로 ends 줄만 그려 흰 선 가운데까지 거리. (2px 안 비율, 화면별 평균의 평균, 화면별 글) 또는 None."""
        try:
            els = HG._line_elements(dataclasses.replace(sv, hidden=()))
        except ValueError:  # 예: 3점 반지름이 코너 직선까지 거리보다 짧음
            return None
        pts = [p for k, p in els if k.endswith(ends)]
        if not pts:
            return None
        pts = np.concatenate(pts)
        hits = tot = 0
        meds, per = [], []
        for vname, img, H, prep in use_views:
            Hv = HG.refine_best(img, H, sv, rounds=4, prep=prep)[0] if a.refine else H
            dist = _line_center_dist(Hv, prep, pts, cap)
            if dist is None:
                per.append("-")
                continue
            hits += int((dist <= a.tol).sum())
            tot += len(dist)
            meds.append(float(np.mean(dist)))
            per.append(f"{float(np.mean(dist <= a.tol)):.0%}/{np.mean(dist):.1f}")
        return (hits / tot, float(np.mean(meds)), per) if tot else None

    groups = [params] if a.joint else [[p] for p in params]
    for grp in groups:
        names = [n for n, _ in grp]
        ends = tuple(dict.fromkeys(e for n in names for e in _SPEC_PARAM_ELEMENTS[n]))
        use_views = free_views if (free_views is not None and any(n in _SPEC_FREE for n in names)) else views
        print(f"[{' × '.join(names)}] 지금 값 {' '.join(str(getattr(spec, n)) for n in names)}  "
              f"(값: 흰 선 가운데 {a.tol:g}px 안 비율 / 평균 거리 px, 화면별)")
        table = []
        for combo in itertools.product(*[vals for _, vals in grp]):
            r = measure(dataclasses.replace(spec, **dict(zip(names, combo))), ends, use_views)
            if r is None:
                if len(grp) == 1:
                    print(f"  {combo[0]:7.3f}: 규격으로 그릴 수 없거나 보이는 줄이 없음 — 건너뜀")
                continue
            table.append((combo, *r))
        if not table:
            print("  보이는 줄이 없습니다")
            continue
        top = min(table, key=lambda r: (round(r[2], 2), -r[1]))
        shown = table if len(grp) == 1 else sorted(table, key=lambda r: (round(r[2], 2), -r[1]))[:12]
        if len(grp) > 1:
            print(f"  (조합 {len(table)}개 중 평균 거리 작은 {len(shown)}개)")
        for combo, frac, med, per in shown:
            print("  " + " ".join(f"{v:7.3f}" for v in combo) + f": {frac:.0%} / {med:.2f}px  " + " ".join(per)
                  + ("  ← 가장 잘 맞음" if combo == top[0] else ""))
        for n, v in zip(names, top[0]):
            best_vals[n] = v
            if abs(v - getattr(spec, n)) > 1e-9:
                print(f"  → {n}: {getattr(spec, n)} 보다 {v} 이 칠한 라인에 더 잘 맞습니다")
    if a.out:
        d = json.loads(Path(a.spec).read_text(encoding="utf-8")) if Path(a.spec).exists() else {"base": spec.name}
        d.update(best_vals)
        d["name"] = Path(a.out).stem
        Path(a.out).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"저장: {a.out} {best_vals}" + (" (hidden 은 옛 값 기준 — hidden-lines 로 다시 찾으세요)" if d.get("hidden") else ""))
    if a.calib_out:
        # 고친 규격으로 캘리브레이션 H 를 다시 맞춘다. 옛 규격으로 맞춘 H 는 틀린 줄에 맞게 늘어나 있어서 그냥 다시 맞추면 그
        # 자리에 멈춘다 (합성 실험: 7.15m 로 맞춘 앵커를 6.75m 규격으로 다시 맞춰도 0.30m 어긋난 채) → 림 중심 크기 찾기부터.
        new = dataclasses.replace(spec, **best_vals)
        od = Path(a.calib_out)
        od.mkdir(parents=True, exist_ok=True)
        fv = {v[0]: v[2] for v in free_views} if free_views is not None else {}
        for (vname, img, H, prep), (c, d, la) in zip(views, metas):
            s0 = HG.refine_homography(img, H, new, iterations=0, prep=prep)[1]
            Hn, sn, scale = _rim_rescale(img, fv.get(vname, H), new, prep)
            sup = HG.line_support(prep.dist, Hn, new, ignore=prep.ignore)
            d2 = dict(d)
            d2["H_court_to_image"] = Hn.tolist()
            if la is not None:
                d2["lens"] = la.as_dict()
            d2["spec"] = Path(a.out).stem if a.out else new.name
            d2["made_by"] = "spec-fit"
            d2["line_score"] = round(float(sn), 4)
            d2["support"] = list(map(int, sup))
            d2["refit_from"] = Path(c).name
            dst = od / Path(c).name
            dst.write_text(json.dumps(d2, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{vname}: 고친 규격으로 다시 맞춤 일치율 {s0:.3f} → {sn:.3f}, 크기 x {scale[0]:.2f}·y {scale[1]:.2f}배, "
                  f"코트 {HG.court_shift_m(H, Hn, img.shape, spec):.2f}m 옮겨짐 → {dst}")


def _parse_pt(s: str, lm: dict) -> tuple[str, tuple[float, float], tuple[float, float]]:
    """'L_ft_bot=640,360' 또는 '5.8,5.05=640,360' (코트 x,y m = 원본 화면 u,v)."""
    if "=" not in s:
        sys.exit(f"--pt 형식: 이름=u,v 또는 x,y=u,v ({s})")
    left, right = s.split("=", 1)
    try:
        u, v = (float(x) for x in right.split(","))
    except ValueError:
        sys.exit(f"--pt 화면 좌표를 읽을 수 없습니다: {s}")
    left = left.strip()
    if left in lm:
        return left, tuple(map(float, lm[left])), (u, v)
    try:
        x, y = (float(q) for q in left.split(","))
    except ValueError:
        sys.exit(f"--pt 랜드마크 이름이 아니고 x,y 도 아닙니다: {left} (이름: {', '.join(sorted(lm))})")
    return left, (x, y), (u, v)


def cmd_calib_points(a):
    """원본 화면에서 찾은 코트 랜드마크 화소 좌표(--pt 4개 이상)로 그 화면 하나의 코트 H 를 만든다 (창 없이).

    주 카메라가 아닌 화면(골대 아래 낮은 카메라, 측면 카메라)은 기준 캘리브레이션 화면과 특징점이 이어지지 않아 frame-fit 이
    안 된다 (실제 KBA D201: 806s·4825s). 그 화면에 보이는 키 모서리·자유투 라인 끝·코너 3점 끝 같은 점을 찍어 맞춘다.
    렌즈 휨 k1 을 --k-min~--k-max 에서 바꿔 가며 찍은 점을 펴서 H 를 맞추고, --refine 이면 흰 선에 다시 맞춘 뒤
    찍은 점에서 --max-point-px 안에 남는 것만 받는다. 고르기: 흰 선에 맞춘 것(줄 검사 통과, 일치율) → 찍은 점 오차.
    점이 6개 이상이면 휨도 점만으로 정해지고, 4~5개면 k1 을 --k1 로 정해 주는 것이 낫다.
    결과 JSON(t_sec, lens 포함)은 shot --calib·judge-shots 의 기준 화면으로 그대로 쓴다."""
    from .lens import Lens, canvas_ignore

    spec = _spec(a.spec)
    raw_v = Video(a.video)
    raw = raw_v.frame_at(float(a.t))
    h, w = raw.shape[:2]
    lm = C.landmarks(spec)
    pts = [_parse_pt(s, lm) for s in a.pt]
    if len(pts) < 4:
        sys.exit("--pt 가 4개 이상 필요합니다")
    names = [p[0] for p in pts]
    court = np.array([p[1] for p in pts], float)
    uv = np.array([p[2] for p in pts], float)
    graphics_raw = _graphics_raw(raw_v, 0.0, raw_v.duration or 600.0, a.graphics_box, auto=not a.no_graphics_mask)
    ks = [float(a.k1)] if a.k1 is not None else [round(float(k), 4) for k in np.arange(a.k_min, a.k_max + 1e-9, a.k_step)]
    cands = []
    for k in ks:
        lens = Lens(k, w, h)
        cu = lens.undistort_pts(uv) if not lens.is_identity else uv
        H, _ = cv2.findHomography(court, cu, 0)
        if H is None:
            continue
        H = H / H[2, 2]

        def point_err(Hx):
            p = HG.project(Hx, court)
            p = lens.distort_pts(p) if not lens.is_identity else p
            return float(np.mean(np.hypot(*(p - uv).T)))

        canvas = lens.undistort(raw) if not lens.is_identity else raw
        ign = canvas_ignore(lens, graphics_raw) if not lens.is_identity else graphics_raw
        e0 = point_err(H)
        sc, sup = HG.refine_homography(canvas, H, spec, iterations=0, ignore=ign, return_support=True)[1:]
        Hb, eb = H, e0
        if a.refine:
            Hr, scr, supr = HG.refine_best(canvas, H, spec, ignore=ign, rounds=4, wide_px=int(a.wide_px))
            er = point_err(Hr)
            if er <= a.max_point_px and (HG.support_ok(supr), scr) > (HG.support_ok(sup), sc):
                Hb, eb, sc, sup = Hr, er, scr, supr
        cands.append({"k": k, "H": Hb, "err": eb, "err0": e0, "score": float(sc), "sup": tuple(sup),
                      "ok": bool(HG.support_ok(sup)), "lens": lens, "canvas": canvas})
    if not cands:
        sys.exit("H 를 맞추지 못했습니다 (점이 한 직선 위에 몰렸는지 확인)")
    if a.refine:
        best = max(cands, key=lambda c: (c["ok"], round(c["score"], 2), -c["err"]))
    else:
        best = min(cands, key=lambda c: c["err0"])
    for c in sorted(cands, key=lambda c: c["k"]):
        print(f"k1 {c['k']:+.2f}: 찍은 점 오차 {c['err0']:.1f}px → {c['err']:.1f}px, 일치율 {c['score']:.3f} "
              f"줄 {c['sup'][1]}/{c['sup'][0]}" + (" ←" if c is best else ""))
    lens = best["lens"]
    d = {"spec": spec.name, "t_sec": float(a.t), "H_court_to_image": best["H"].tolist(), "made_by": "calib-points",
         "line_score": round(best["score"], 4), "support": list(best["sup"]), "point_err_px": round(best["err"], 2),
         "points": [{"name": n, "court": list(map(float, c)), "uv": list(map(float, p))} for n, c, p in zip(names, court, uv)]}
    if not lens.is_identity:
        d["lens"] = lens.as_dict()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    img = best["canvas"].copy()
    HG.draw_court(img, best["H"], spec, (0, 255, 255), 2)
    cu = lens.undistort_pts(uv) if not lens.is_identity else uv
    for n, (pu, pv), q in zip(names, cu, HG.project(best["H"], court)):
        cv2.circle(img, (int(round(pu)), int(round(pv))), 6, (0, 0, 255), 2)
        cv2.circle(img, (int(round(q[0])), int(round(q[1]))), 2, (0, 255, 0), -1)
        cv2.putText(img, n, (int(pu) + 8, int(pv) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    image = a.image or str(Path(a.out).with_suffix(".jpg"))
    cv2.imwrite(image, img)
    print(f"저장: {a.out} (k1 {best['k']:+.2f}, 찍은 점 오차 {best['err']:.1f}px, 일치율 {best['score']:.3f}), 그림 {image}")


def _pre_motion(v, t: float, ignore=None, span: float = 2.0, step: float = 0.25, width: int = 320) -> float:
    """슛 앞 span 초 동안 화면 움직임: step 초 간격, 가로 width px 로 줄인 흑백 화면끼리 평균 밝기 차(0~255)의 중앙값.
    자유투는 카메라도 선수도 거의 멈춰 있어 낮고, 경기 중 슛은 카메라 팬·선수 움직임으로 높다 — 자유투 자리(ft_spot)와 함께
    점수판 없이 자유투를 가르는 단서. 화면 전환(컷)이 한 번 끼어도 중앙값이라 덜 흔들린다. 방송 그래픽(ignore)은 뺀다."""
    start = max(0.0, t - span)
    prev, diffs, keep = None, [], None
    for tt, f in v.iterate(step=step, start=start, end=max(start, t - step)):
        h, w = f.shape[:2]
        size = (width, max(1, int(round(h * width / w))))
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA).astype(np.float32)
        if keep is None:
            keep = (np.ones(g.shape, bool) if ignore is None
                    else cv2.resize(ignore.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) == 0)
        if prev is not None:
            diffs.append(float(np.mean(np.abs(g - prev)[keep])))
        prev = g
    return float(np.median(diffs)) if diffs else float("nan")


def cmd_judge_shots(a):
    """슛마다 그 화면에서 코트를 따로 맞춰(frame-fit) 판정한다. 추적 없이 슛 화면 하나만 쓴다.

    줌 렌즈 중계는 줌마다 렌즈 휨이 달라 k1 하나로 편 화면을 따라가는 추적이 쿼터 뒤로 갈수록 틀린다 (실제 KBA D201 3·4쿼터).
    슛 화면마다 _FrameFitter 로 k1·H 를 고르고, 원본 화면 발 위치(u, v)를 그 렌즈로 펴서 판정한다 (3점 라인 보정 포함).
    같은 자리로 모인 다른 기준 화면 후보들로도 판정해 라인까지 거리의 범위(ff_margin_lo~hi)를 내고, 2점/3점이 갈리면
    라인근처(near_line)로 둔다. 슛마다 바로 --out 에 쓰므로 끊겨도 다시 돌리면 끝난 슛은 건너뛴다(--redo 로 처음부터).
    출력은 rejudge 와 같은 열(+ ff_*). 자유투 표시와 사람 라인 판정(line_call)은 지킨다."""
    from . import scorecheck as SC
    from .lens import Lens

    spec = _spec(a.spec)
    raw_v = Video(a.video)
    graphics_raw = _graphics_raw(raw_v, 0.0, raw_v.duration or 600.0, a.graphics_box, auto=not a.no_graphics_mask)
    rows = SC.read_csv(a.shots)
    done: dict = {}
    if Path(a.out).exists() and not a.redo:
        for r in SC.read_csv(a.out):
            if r.get("ff_votes", "") != "" and _shot_key(r, calib_only=a.calib_only):
                done[_shot_key(r, calib_only=a.calib_only)] = r
    ff = _FrameFitter(raw_v, a.calib, spec, Lens.load(a.lens) if a.lens else None, graphics_raw, a.k_min, a.k_max,
                      a.k_step, a.wide_px, agree_m=a.agree_m, min_score=a.min_score)
    img_dir = Path(a.img_dir) if a.img_dir else None
    if img_dir is not None:
        img_dir.mkdir(parents=True, exist_ok=True)
    out: list[dict] = []

    def flush(rest):
        keys = list(dict.fromkeys(k for r in out + rest for k in r))
        _write_csv(a.out, [{k: r.get(k, "") for k in keys} for r in out + rest])

    for i, r in enumerate(rows):
        key = _shot_key(r, calib_only=a.calib_only)
        if key and key in done:
            if done[key].get("pre_motion", "") == "" and not a.no_motion:
                done[key]["pre_motion"] = round(_pre_motion(raw_v, float(r["t_sec"]), graphics_raw), 2)
            out.append(done[key])
            continue
        r2 = dict(r)
        if not key:
            out.append(r2)
            continue
        t = float(r["t_sec"])
        u, v = (None, None) if key.endswith("|-|-") else (float(r["u"]), float(r["v"]))
        side = r.get("side") if r.get("side") in ("left", "right") else a.side
        foot = r.get("foot_point") if r.get("foot_point") in ("mid", "toe") else "mid"
        r2["pre_motion"] = "" if a.no_motion else round(_pre_motion(raw_v, t, graphics_raw), 2)
        raw = raw_v.frame_at(t)
        t0 = time.time()
        best, info, members = ff.choose(raw, ff.candidates(raw, side=side))
        near_s, own, own_votes, why, near_agree, near_foot, near_score = "", None, info["votes"], "", "", "", ""
        if a.near_s > 0 and (best is None or (info["votes"] < a.min_votes and info["routes"] >= a.min_votes)):
            # 슛 화면에서 기준 화면들이 한 자리로 모이지 않으면(선수에 라인이 가림·흐림) 바로 옆 화면에서 맞춰 옮겨 온다
            own = best
            for dt in _near_offsets(a.near_s, a.near_step):
                if t + dt < 0:
                    continue
                raw2 = raw_v.frame_at(t + dt)
                b2, i2, m2 = ff.choose(raw2, ff.candidates(raw2, side=side))
                if b2 is None or i2["votes"] < a.min_votes:
                    continue
                cb = ff.carry(raw2, raw, b2)
                if cb is None:
                    continue
                cm = [c for c in (ff.carry(raw2, raw, m, refine=False) for m in m2) if c is not None]
                kf = ff.key_fit(raw, cb)
                best, info, members, near_s = cb, dict(i2, key_fit="" if kf is None else round(kf, 3)), cm, round(dt, 2)
                why = "few_votes"
                break
        elif a.near_s > 0 and a.near_below > 0 and best is not None and best["score"] < a.near_below:
            # 슛 화면 일치율이 낮으면(흐림·가림) 기준 화면들이 한 자리로 모여도 같이 틀린 자리일 수 있다 → 일치율이 높은 옆 화면들이
            # 슛 화면에서 서로 같은 자리로 모이고 그 자리가 슛 화면 결과와 다를 때만 바꾼다
            nc = _near_consensus(ff, raw_v, raw, t, side, best, a.near_s, a.near_step, a.min_votes, a.near_gain, a.agree_m,
                                 a.near_agree, foot=None if u is None else (u, v), foot_m=a.near_foot_m)
            if nc is not None:
                near_foot = 0.0 if u is None else round(ff.foot_gap(nc[0], best, u, v), 2)
                near_score = round(nc[0]["score"], 3)
            if nc is None:
                why = "low_score_none"  # 옆 화면이 같은 자리로 모이지 않음 → 슛 화면 결과 그대로
            elif ff.gap(nc[0], best) <= a.agree_m and near_foot <= a.near_foot_m:
                why, near_agree = "low_score_same", nc[4]  # 옆 화면들도 같은 자리(화면 전체·발 자리 모두) → 그대로
            elif nc[0]["score"] < best["score"]:
                why, near_agree = "low_score_worse", nc[4]  # 옮겨 온 H 가 슛 화면 흰 선에 더 안 맞음 → 그대로
            else:
                own = best
                cb, i2, cm, dt, n_ag = nc
                kf = ff.key_fit(raw, cb)
                best, info, members, near_s = cb, dict(i2, key_fit="" if kf is None else round(kf, 3)), cm, round(dt, 2)
                why, near_agree = "low_score", n_ag
        took = time.time() - t0
        for k in _CALL_KEYS + _FF_KEYS + ("court_points", "h_source", "h_gap_s", "h_agree_m", "h_votes", "h_cam_px", "h_reject"):
            r2.pop(k, None)
        is_ft = str(r.get("zone", "")).upper() == "FT"
        if best is None:
            r2.update({k: "" for k in _CALL_KEYS + _FF_KEYS + ("court_points",)})
            r2.update({"h_source": "none", "ff_votes": 0, "ff_routes": 0})
            if side:
                r2["side"] = side
            if is_ft:
                r2.update({"points": 1, "zone": "FT", "zone_kr": "자유투"})
            out.append(r2)
            print(f"{r.get('time') or t} {r.get('team', '')}: 기준 화면과 못 맞춤 (좌표 없음)")
            flush(rows[i + 1:])
            continue
        if u is None:  # 발 없음: 그 화면 코트 맞춤만 저장 (auto-foot --calib-dir 가 림 자리·코트 밖 판정에 씀)
            r2.update({"h_source": "frame-fit" if near_s == "" else "frame-fit-near", "ff_k1": best["k"],
                       "ff_score": round(best["score"], 3), "ff_votes": info["votes"], "ff_routes": info["routes"],
                       "ff_near_s": near_s, "ff_near_why": why})
            if img_dir is not None:
                ff.save(img_dir, f"shot_{t:.2f}".replace(".", "_"), raw, t, best, info)
            out.append(r2)
            print(f"{r.get('time') or t} {r.get('team', '')}: 코트 맞춤만 (일치율 {best['score']:.2f}, 같은 자리 "
                  f"{info['votes']}/{info['routes']}, {took:.0f}초)")
            flush(rows[i + 1:])
            continue
        lt = ff.lens_of(best["k"])
        canvas = lt.undistort(raw)
        uc, vc = lt.undistort_pts([[u, v]])[0]
        call = HG.classify_click(best["H"], float(uc), float(vc), spec, side=side, frame=canvas, ignore=ff.ignore_of(best["k"]),
                                 foot=foot)
        calls = []
        for m in members:
            lm = ff.lens_of(m["k"])
            cm = canvas if m["k"] == best["k"] else lm.undistort(raw)
            um, vm = lm.undistort_pts([[u, v]])[0]
            calls.append(HG.classify_click(m["H"], float(um), float(vm), spec, side=call.side, frame=cm,
                                           ignore=ff.ignore_of(m["k"]), foot=foot))
        margins = [c.margin for c in calls] or [call.margin]
        split = len({c.points for c in calls} | {call.points}) > 1
        if split:
            call.near_line = True
        r2.update(call.as_dict())
        r2["court_points"] = call.points
        r2.update({"h_source": "frame-fit" if near_s == "" else "frame-fit-near", "ff_k1": best["k"], "ff_score": round(best["score"], 3),
                   "ff_support": "/".join(map(str, best["sup"])), "ff_anchor": best["anchor"], "ff_votes": info["votes"],
                   "ff_routes": info["routes"], "ff_agree_anchors": " ".join(sorted(m["anchor"] for m in members)),
                   "ff_rival_score": info["rival_score"], "ff_rival_votes": info["rival_votes"],
                   "ff_rival_gap_m": info["rival_gap_m"], "ff_margin_lo": round(min(margins), 2),
                   "ff_margin_hi": round(max(margins), 2), "ff_split": split, "ff_near_s": near_s,
                   "ff_key_fit": info.get("key_fit", ""), "ff_rival_key_fit": info.get("rival_key_fit", ""),
                   "ff_own_votes": "" if near_s == "" else own_votes,
                   "ff_own_gap_m": "" if near_s == "" or own is None else round(ff.gap(best, own), 2),
                   "ff_near_why": why, "ff_own_score": "" if near_s == "" or own is None else round(own["score"], 3),
                   "ff_near_agree": near_agree, "ff_near_foot_m": near_foot, "ff_near_score": near_score})
        if r.get("line_call") in ("on", "behind"):
            r2["points"] = 2 if r["line_call"] == "on" else 3
        if is_ft:
            r2.update({"points": 1, "zone": "FT", "zone_kr": "자유투"})
        out.append(r2)
        print(f"{r.get('time') or t} {r.get('team', '')} {r.get('result', '')}: {r2['points']}점 {r2.get('zone_kr', '')} "
              f"라인까지 {r2['margin_m']}m ({r2['ff_margin_lo']}~{r2['ff_margin_hi']})"
              + (" 라인근처" if call.near_line else "") + (" 기준 화면끼리 갈림" if split else "")
              + f"  [k1 {best['k']:+.2f} 일치율 {best['score']:.2f} 같은 자리 {info['votes']}/{info['routes']} 기준 {best['anchor']}"
              + (f" 키 색 {info['key_fit']}" if info.get("key_fit", "") != "" else "")
              + (f", 다른 자리 최고 {info['rival_score']}({info['rival_votes']}표)" if info["rival_score"] != "" else "")
              + (f", 옆 화면 {near_s:+.2f}s 에서 옮겨 옴" if near_s != "" else "")
              + (f"(슛 화면 일치율 {own['score']:.2f}, 옆 화면 {near_agree}개가 같은 자리)" if why == "low_score" else "")
              + f", {took:.0f}초]")
        if img_dir is not None:
            stem = f"shot_{t:.2f}".replace(".", "_")
            ff.save(img_dir, stem, raw, t, best, info)
            img = canvas.copy()
            HG.draw_court(img, best["H"], spec, (0, 255, 255), 2)
            cv2.circle(img, (int(round(uc)), int(round(vc))), 7, (0, 0, 255), 2)
            cv2.putText(img, f"{t:.2f}s {r2['points']}pt margin {r2['margin_m']:+.2f} votes {info['votes']}/{info['routes']}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)
        flush(rows[i + 1:])
    flush([])
    fit = [r for r in out if str(r.get("h_source", "")).startswith("frame-fit")]
    n_low = sum(1 for r in fit if int(r.get("ff_votes") or 0) < a.min_votes)
    n_near = sum(1 for r in fit if r.get("h_source") == "frame-fit-near")
    n_lowsc = sum(1 for r in fit if r.get("ff_near_why") == "low_score")
    print(f"저장: {a.out} ({len(out)}개, 판정 {len(fit)}개, 옆 화면에서 옮겨 옴 {n_near}개(일치율 낮아서 {n_lowsc}개), "
          f"같은 자리 기준 화면 {a.min_votes}개 미만 {n_low}개)")


def _shot_geometry(calib_dir, t: float, shape, spec, margin: float = 1.0):
    """judge-shots --img-dir 가 슛마다 남긴 그 화면 캘리브레이션(shot_<t>.json: 편 화면 H·렌즈)에서 림 자리(원본 화면,
    화면 안의 것만)와 코트 중앙 자리, 원본 화면 발 자리 → 코트 안(± margin m)인지 판정 함수. 없으면 None."""
    from . import camera as CAM
    from .lens import Lens

    f = Path(calib_dir) / (f"shot_{t:.2f}".replace(".", "_") + ".json")
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    H = np.array(d["H_court_to_image"], float)
    h, w = shape[:2]
    ld = d.get("lens") or {"k1": 0.0, "width": w, "height": h, "pad": 0}
    lens = Lens(float(ld["k1"]), int(ld["width"]), int(ld["height"]), int(ld.get("pad", -1)))
    cw, ch = lens.canvas_size
    cam = CAM.from_homography(H, (ch, cw), cx=lens.center[0] + lens.pad, cy=lens.center[1] + lens.pad)
    rims = []
    if cam is not None:
        for side in ("left", "right"):
            q = lens.distort_pts([CAM.rim_point(cam, spec, side)])[0]
            if np.all(np.isfinite(q)) and 0 <= q[0] < w and 0 <= q[1] < h:
                rims.append((side, (float(q[0]), float(q[1]))))
    mid = lens.distort_pts(HG.project(H, [[spec.length / 2.0, spec.width / 2.0]]))[0]
    Hi = np.linalg.inv(H)

    def court_of(u, v):
        c = HG.project(Hi, lens.undistort_pts([[u, v]]))[0]
        return float(c[0]), float(c[1])

    def on_court(u, v):
        x, y = court_of(u, v)
        return bool(-margin <= x <= spec.length + margin and -margin <= y <= spec.width + margin)

    rims3d = {side: (spec.rim_from_baseline if side == "left" else spec.length - spec.rim_from_baseline, spec.width / 2.0,
                     CAM.RIM_HEIGHT) for side in ("left", "right")}
    ball_r = None  # 림 자리 공 반지름(px): 초점 거리 × 0.121m / 림 깊이
    if cam is not None and rims:
        P = CAM.proj_matrix(cam)
        deps = [abs(float((P @ np.r_[rims3d[sd], 1.0])[2])) for sd, _ in rims]
        ball_r = float(np.mean([cam.f * 0.121 / dp for dp in deps if dp > 1e-6])) if any(dp > 1e-6 for dp in deps) else None
    return {"rims": rims, "mid": (float(mid[0]), float(mid[1])), "on_court": on_court, "court_of": court_of, "cam": cam,
            "lens": lens, "rims3d": rims3d, "ball_r": ball_r}


def _rim_crop(rim, mid, shape, size: int):
    """림 자리에서 코트 가운데 쪽으로 뻗은 size x size 원본 해상도 자르기 (x0, y0, w, h): 림이 가로 20% 자리, 세로 35% 자리."""
    h, w = shape[:2]
    cw, ch = min(size, w), min(size, h)
    x0 = rim[0] - (0.2 if mid[0] >= rim[0] else 0.8) * cw
    y0 = rim[1] - 0.35 * ch
    return int(min(max(0, x0), w - cw)), int(min(max(0, y0), h - ch)), cw, ch


def _auto_shooter(det, raw_v, t: float, ignore, a, orb, matcher, geo=None, team_of=None, team=None) -> dict:
    """슛 시각 t 의 슈터. 반환 {"shooter": Det|None, "why": 방법 또는 못 찾은 이유, "tau": 공이 손을 떠난 시각(t 기준 초),
    "info": 진단 열, "cands": 3D 후보(팀 색 고르기용), "labs": 코트 안 사람들 유니폼 색}.
    1) 날아가는 공: t-0.3 ~ t+flight_s 화면(--flight-step 간격)의 공 후보(신발·로고·그래픽·색 거름, DT.ball_candidates)를
       화면 이동(특징점, 이웃 화면끼리 이어 붙임 — 카메라가 공을 따라 돌아도)으로 t 화면 좌표에 옮겨 2차 곡선 길을 맞춘다
       (DT.flight_fit).
    2) geo(그 화면 캘리브레이션, _shot_geometry)가 있으면: 공은 림 주변을 원본 해상도로 잘라 찾고(--crop, 통째로 줄여 넣으면
       공이 5px 남짓이라 거의 못 잡음 — 실제 KBA 2판 112 중 35), 길은 림을 지나야 하며(들어간 슛), 코트 밖 사람은 뺀다.
       그리고 카메라·림(3D)·중력으로 3D 공 길을 맞춰(camera.ballistic_fit, 화면 오차 --fit3d-px 안) 바닥 자취(림 → 슈터
       곧은 선)와 그 자리 공 높이로 슈터를 고른다(DT.ray_candidates, 방법 flight3d). 화면에서 겹친 앞의 수비·뒤의 사람을
       가른다 (실제 KBA 3판 2D 되짚기: 40px 넘게 틀린 32개 중 상대 팀 21).
    3) 3D 가 안 되면 2D 길을 --back 초까지 거꾸로 따라가 손 자리에 드는 사람(DT.release_shooter, 방법 flight).
    공이 손을 떠난 시각 짐작이 t 와 --repick-s 넘게 다르면(슛 시각을 샷클록으로 짐작해 ±1초 틀릴 때) 그 시각 화면의 사람들을
    화면 이동으로 t 화면 좌표에 옮겨 다시 고른다(열 auto_pick_s). 슛 시각 앞은 --pre-s 초부터 본다.
    4) 공 길이 안 되면 --hold-fallback 일 때만 t 화면 한 장에서 공(거른 것)을 든 사람 (실제 KBA 2판: 8개 중 2개만 맞음).
    공 후보는 모델 검출에 더해 움직이는 주황 덩어리(DT.motion_balls, --no-motion-balls 로 끔)도 쓴다.
    team_of(유니폼 색 Lab → 팀 이름, --team-colors)가 있으면 득점 팀(team) 사람만 후보로 (실제 4판 틀린 25 중 15 가 상대 팀).
    진단: 공 후보 점 수(auto_ball_pts), 공 길에 든 점 수(auto_flight_pts), 슛 화면 사람 수(auto_people), 림을 지난 시각(auto_rim_s),
    3D 화면 오차(auto_3d_px)·공 빠르기(auto_speed_ms)·슈터 발 위 공 높이(auto_ball_z_m)·선에서 거리(auto_ray_perp_m)·
    림까지 바닥 거리(auto_rim_dist_m)·후보 수(auto_ray_cands)."""
    from . import camera as CAM
    from . import detect as DT

    ref = raw_v.frame_at(t)
    dets_ref = det(ref, conf=a.conf, ball_conf=a.ball_conf)
    rims, crops = [], [None]
    if geo is not None:
        rims = geo["rims"]
        if rims and a.crop > 0:
            crops = [_rim_crop(q, geo["mid"], ref.shape, a.crop) for _, q in rims]

    def prep_people(frame, dets, M=None):
        """그 화면 사람들 → (t 화면 좌표로 옮긴 사람, 유니폼 색, 팀, 팀 거른 수). 그래픽 자리·코트 밖·상대 팀 색 빼기."""
        ppl = [d for d in dets if d.cls == DT.PERSON]
        if ignore is not None:
            h, w = ignore.shape[:2]
            ppl = [d for d in ppl if not ignore[min(h - 1, max(0, int(d.foot[1]))), min(w - 1, max(0, int(d.foot[0])))]]
        labs_ = [DT.torso_lab(frame, p) for p in ppl]
        if M is not None:
            ppl = [DT.map_det(p, M) for p in ppl]
        if geo is not None:
            keep = [i for i, p in enumerate(ppl) if geo["on_court"](*p.foot)]
            ppl, labs_ = [ppl[i] for i in keep], [labs_[i] for i in keep]
        tcls, n = None, ""
        if team_of is not None and team:
            # 기본: 상대 팀 색이 분명한 사람만 뺀다(이름 없는 묶음 — 심판·섞인 것 — 과 색을 못 잰 사람은 남김).
            # --team-strict: 득점 팀 색인 사람만. (실제 KBA 5판 strict: 상대 팀 오류 15 → 1 이지만 진짜 슈터가 자기 팀
            # 묶음에 든 것이 D202 19/40 뿐이라 찾음 48 → 31)
            tcls = [None if lab is None else team_of(lab) for lab in labs_]
            keep = [i for i, c in enumerate(tcls) if (c == team if a.team_strict else c in (team, None))]
            n = len(keep)
            ppl, labs_, tcls = [ppl[i] for i in keep], [labs_[i] for i in keep], [tcls[i] for i in keep]
        return ppl, labs_, tcls, n

    people, labs, team_cls, n_team = prep_people(ref, dets_ref)
    res = {"shooter": None, "why": "", "tau": None, "cands": [], "labs": labs, "team_cls": team_cls, "people": people}
    r_ball = geo.get("ball_r") if geo is not None else None
    r_range = (max(1.5, 0.5 * r_ball), 2.0 * r_ball + 2) if r_ball else (2.0, 14.0)

    def balls(f, dk_full=None, prev=None):
        if crops == [None]:
            dk = dk_full if dk_full is not None else det(f, conf=a.conf, ball_conf=a.ball_conf)
        else:
            dk = [d for c in crops for d in DT.detect_in(det, f, c, conf=a.conf, ball_conf=a.ball_conf)]
        if prev is not None and not a.no_motion_balls:
            dk = dk + [d for c in crops for d in DT.motion_balls(f, prev, c, r_range=r_range)]
        return DT.ball_candidates(dk, f, ignore)

    gref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    step = a.flight_step
    pts = [(0.0, *b.center) for b in balls(ref, dets_ref)]
    Ms = {0.0: np.eye(3)}  # 화면 시각(t 기준) → 그 화면에서 t 화면으로
    for direction, last in ((-1, int(round(a.pre_s / step))), (1, int(round(a.flight_s / step)))):
        M, gprev = np.eye(3), gref
        for k in range(1, last + 1):
            tt = t + direction * step * k
            if tt < 0:
                break
            try:
                f = raw_v.frame_at(tt)
            except ValueError:
                break
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            F = HG.pair_motion(g, gprev, orb=orb, matcher=matcher)
            if F is None:  # 화면 전환 — 이 방향은 여기까지
                break
            warped = cv2.warpPerspective(gprev, np.linalg.inv(F), (g.shape[1], g.shape[0]))
            M, gprev = M @ F, g
            Ms[round(direction * step * k, 3)] = M.copy()
            for b in balls(f, prev=warped):
                q = M @ np.array([b.center[0], b.center[1], 1.0])
                pts.append((direction * step * k, q[0] / q[2], q[1] / q[2]))
    why = "no_flight" if not (geo is not None and not rims) else "no_rim_in_view"
    info = {"auto_ball_pts": len(pts), "auto_flight_pts": 0, "auto_people": len(people), "auto_team_people": n_team,
            "auto_rim_s": "", "auto_3d_px": "", "auto_speed_ms": "", "auto_ball_z_m": "", "auto_ray_perp_m": "",
            "auto_rim_dist_m": "", "auto_ray_cands": "", "auto_pick_s": ""}
    res["info"] = info
    fit = None
    if geo is None or rims or not a.need_rim:
        fit = DT.flight_fit(pts, tol=a.flight_tol, through=[q for _, q in rims] or None, through_tol=a.rim_tol)
    if fit is None:
        if a.hold_fallback:
            shooter, _, why0 = DT.pick_shooter(people + DT.ball_candidates(dets_ref, ref, ignore))
            if shooter is not None:
                res.update({"shooter": shooter, "why": "ball_in_box", "tau": 0.0})
                return res
            why = f"{why}/{why0}"
        res["why"] = why
        return res
    cx, cy, inl = fit
    info["auto_flight_pts"] = len(inl)
    t_first, t_last = min(pts[i][0] for i in inl), max(pts[i][0] for i in inl)
    ball3d = None
    if rims:
        side, (tr, _) = min(((sd, DT.pass_time(cx, cy, q, t_first - 0.1, t_last + 0.5)) for sd, q in rims),
                            key=lambda x: x[1][1])
        info["auto_rim_s"] = round(tr, 2)
        if geo.get("cam") is not None:
            lens = geo["lens"]
            obs = [(pts[i][0], *lens.undistort_pts([pts[i][1:]])[0]) for i in inl]
            bf = CAM.ballistic_fit(CAM.proj_matrix(geo["cam"]), obs, geo["rims3d"][side], (t_first + 0.1, t_last + 0.8),
                                   max_speed=a.max_speed)
            if bf is not None:
                w3, T3, err3 = bf
                info.update({"auto_3d_px": round(err3, 1), "auto_speed_ms": round(float(np.linalg.norm(w3)), 1)})
                if err3 <= a.fit3d_px:
                    ball3d = (geo["rims3d"][side], w3, T3)

    def select(ppl, labs_):
        """사람들 중 슈터 → (슈터, 방법, 손 떠난 시각, 3D 후보, 진단) 또는 None."""
        if ball3d is not None:
            feet = [geo["court_of"](*p.foot) for p in ppl]
            cands = DT.ray_candidates(ppl, feet, ball3d[0], ball3d[1], ball3d[2], t_first - 1.0)
            for c in cands:
                c["lab"] = labs_[c["i"]]
            if cands:
                b = cands[0]
                return b["det"], "flight3d", round(b["t"], 2), cands, {
                    "auto_ball_z_m": round(b["z"], 2), "auto_ray_perp_m": round(b["perp"], 2),
                    "auto_rim_dist_m": round(b["dist"], 2), "auto_ray_cands": len(cands)}
        sh, tau_ = DT.release_shooter(ppl, cx, cy, t_first, back=a.back)
        if sh is not None:
            return sh, "flight", round(tau_, 2), [], {}
        return None

    sel = select(people, labs)
    if sel is not None:
        want = sel[2]
    elif ball3d is not None:  # 아무도 못 골랐으면 3D 공 길이 손 높이(2.3m)였던 때 (오르는 쪽)
        g2, wz = 0.5 * CAM.G, float(ball3d[1][2])
        dz = ball3d[0][2] - 2.3
        want = ball3d[2] + (wz - np.sqrt(max(0.0, wz * wz + 4 * g2 * dz))) / (2 * g2) if dz > 0 else t_first - 0.15
    else:
        want = t_first - 0.15
    if a.repick_s > 0 and abs(want) > a.repick_s:
        key = min(Ms, key=lambda k: abs(k - want))
        if key != 0.0:
            f = raw_v.frame_at(t + key)
            p2, l2, c2, n2 = prep_people(f, det(f, conf=a.conf, ball_conf=a.ball_conf), Ms[key])
            sel2 = select(p2, l2)
            if sel2 is not None:
                sel = sel2
                people, labs, team_cls = p2, l2, c2
                info.update({"auto_pick_s": key, "auto_people": len(p2), "auto_team_people": n2})
                res.update({"labs": l2, "team_cls": c2, "people": p2})
    if sel is None:
        res["why"] = "flight_no_person"
        return res
    shooter, how, tau, cands, extra = sel
    info.update(extra)
    res.update({"shooter": shooter, "why": how, "tau": tau, "cands": cands})
    return res


def _team_pick(entries, min_share: float = 0.6, min_votes: int = 3):
    """득점 팀 유니폼 색으로 3D 후보 다시 고르기. 코트 안 사람들 가슴 색(Lab)을 두 묶음으로 나누고(k-means), 팀(team 열)마다
    flight3d 로 고른 슈터의 묶음 다수결로 팀 색을 정한다(두 팀이 다른 묶음, 각 min_share 넘게, min_votes 표 넘게일 때만).
    그다음 슛마다 그 팀 묶음의 후보 중 점수가 가장 좋은 사람으로. 팀 색을 못 정하면 아무것도 안 바꾼다. 반환 요약 글."""
    from . import detect as DT

    labs = [l for e in entries for l in e["res"]["labs"] if l is not None]
    if len(labs) < 4:
        return "팀 색: 사람이 적어 안 씀"
    _, cen = DT.team_clusters(labs, k=2)

    def cl(lab):
        return None if lab is None else int(np.argmin(np.linalg.norm(cen - np.asarray(lab, np.float32), axis=1)))

    votes = {}
    for e in entries:
        c = e["res"]["cands"]
        if e["res"]["why"] == "flight3d" and c:
            k = cl(c[0].get("lab"))
            if k is not None:
                votes.setdefault(e["team"], []).append(k)
    team_cl = {}
    for team, v in votes.items():
        k = max(set(v), key=v.count)
        if len(v) >= min_votes and v.count(k) / len(v) >= min_share:
            team_cl[team] = k
    summary = "팀 색: " + ", ".join(f"{tm} 묶음 {max(set(v), key=v.count)} ({v.count(max(set(v), key=v.count))}/{len(v)})"
                                    for tm, v in votes.items())
    if len(team_cl) < 2 or len(set(team_cl.values())) < len(team_cl):
        return summary + " → 못 정해서 안 씀"
    n_change = 0
    for e in entries:
        res = e["res"]
        k = team_cl.get(e["team"])
        res["info"]["auto_team_cl"] = "" if k is None else k
        if k is None or not res["cands"]:
            continue
        mine = [c for c in res["cands"] if cl(c.get("lab")) == k]
        res["info"]["auto_team_ok"] = int(bool(mine))
        if mine and mine[0]["det"] is not res["shooter"]:
            b = mine[0]
            res.update({"shooter": b["det"], "tau": round(b["t"], 2), "why": "flight3d_team"})
            res["info"].update({"auto_ball_z_m": round(b["z"], 2), "auto_ray_perp_m": round(b["perp"], 2),
                                "auto_rim_dist_m": round(b["dist"], 2)})
            n_change += 1
    return summary + f" → 팀 색으로 바꾼 슛 {n_change}개"


def _load_team_colors(path):
    """team-colors JSON ({"clusters": [[L, a, b], ...], "teams": {"팀 이름": 묶음 번호 또는 [번호, ...]}}) → 유니폼 색 Lab →
    팀 이름(또는 None: 심판·두 팀이 섞인 묶음처럼 이름 없는 묶음). 한 팀 유니폼이 두 묶음으로 갈릴 수 있어 여러 번호를 받는다."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    cen = np.array(d["clusters"], float)
    name = {}
    for k, v in d.get("teams", {}).items():
        for i in (v if isinstance(v, list) else [v]):
            name[int(i)] = k
    if len(set(name.values())) < 2:
        sys.exit(f"{path}: teams 에 두 팀 이름과 묶음 번호를 적어 주세요 (예: {{\"홈\": 0, \"어웨이\": 1}})")

    def team_of(lab):
        return name.get(int(np.argmin(np.linalg.norm(cen - np.asarray(lab, float), axis=1))))

    return team_of


def cmd_team_colors(a):
    """경기 하나의 유니폼 색 묶음 만들기 (auto-foot --team-colors 용). 슛 시각 화면마다 코트 안 사람(YOLOX) 가슴 색(Lab)을
    모아 --k 묶음(두 팀 + 심판)으로 나누고, 묶음마다 가슴 조각을 한 줄씩 붙인 그림(--sheet)과 JSON(--out)을 쓴다.
    사람이 그림을 보고 JSON 의 teams 에 {"팀 이름(슛 CSV team 열 값)": 묶음 번호} 를 적는다 — 경기마다 한 번.
    슛 CSV 에 사람이 찍은 발(u, v)이 있으면 발에서 가장 가까운 사람의 묶음을 팀별로 세어 참고로 보여 준다."""
    from . import detect as DT
    from . import scorecheck as SC

    raw_v = Video(a.video)
    ignore = _graphics_raw(raw_v, 0.0, raw_v.duration or 600.0, a.graphics_box, auto=not a.no_graphics_mask)
    det = DT.Detector(a.model, size=a.size)
    spec = _spec(a.spec)
    labs, crops, near = [], [], []
    for r in SC.read_csv(a.shots):
        try:
            t = float(r["t_sec"])
        except (KeyError, TypeError, ValueError):
            continue
        if str(r.get("zone", "")).upper() == "FT":
            continue
        geo = _shot_geometry(a.calib_dir, t, (raw_v.height, raw_v.width), spec, margin=a.court_margin) if a.calib_dir else None
        if a.calib_dir and geo is None:
            continue
        f = raw_v.frame_at(t)
        people = [d for d in det(f, conf=a.conf, ball_conf=1.0) if d.cls == DT.PERSON]
        if ignore is not None:
            h, w = ignore.shape[:2]
            people = [d for d in people if not ignore[min(h - 1, max(0, int(d.foot[1]))), min(w - 1, max(0, int(d.foot[0])))]]
        if geo is not None:
            people = [d for d in people if geo["on_court"](*d.foot)]
        best, best_e = None, 40.0
        for p in people:
            lab = DT.torso_lab(f, p)
            if lab is None:
                continue
            x0, y0, x1, y1 = p.box
            hh = y1 - y0
            crop = f[int(max(0, y0 + 0.15 * hh)):int(y0 + 0.5 * hh), int(max(0, x0)):int(x1)]
            if crop.size == 0:
                continue
            labs.append(lab)
            crops.append(cv2.resize(crop, (32, 40)))
            try:
                e = float(np.hypot(p.foot[0] - float(r["u"]), p.foot[1] - float(r["v"])))
                if e < best_e:
                    best, best_e = len(labs) - 1, e
            except (KeyError, TypeError, ValueError):
                pass
        if best is not None:
            near.append((best, r.get("team", "")))
    if len(labs) < a.k:
        sys.exit("사람이 너무 적습니다")
    cl, cen = DT.team_clusters(labs, k=a.k)
    rows_img = []
    for k in range(a.k):
        idx = [i for i in range(len(labs)) if cl[i] == k][:24]
        row = np.full((44, 24 * 34 + 60, 3), 255, np.uint8)
        cv2.putText(row, str(k), (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        for j, i in enumerate(idx):
            row[2:42, 60 + 34 * j:92 + 34 * j] = crops[i]
        rows_img.append(row)
    if a.sheet:
        Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.sheet, np.vstack(rows_img))
    votes = {}
    for i, team in near:
        votes.setdefault(str(int(cl[i])), {}).setdefault(team, 0)
        votes[str(int(cl[i]))][team] += 1
    counts = [int((cl == k).sum()) for k in range(a.k)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"clusters": np.asarray(cen, float).round(1).tolist(), "counts": counts, "teams": {},
                                       "label_votes": votes}, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in range(a.k):
        print(f"묶음 {k}: {counts[k]}명, 가슴 색 Lab {np.asarray(cen[k]).round(0).tolist()}"
              + (f", 사람이 찍은 발의 사람 팀별 {votes.get(str(k))}" if votes.get(str(k)) else ""))
    print(f"저장: {a.out}" + (f", 그림 {a.sheet}" if a.sheet else "") + " — teams 에 {\"팀 이름\": 묶음 번호} 를 적어 주세요")


def cmd_auto_foot(a):
    """슛마다 슈터를 자동으로 골라(YOLOX ONNX 사람·공, CPU) 발 자리(박스 아래 가운데)를 찍는다 (_auto_shooter, --team-color 면
    득점 팀 유니폼 색으로 다시 고름 _team_pick).

    사람이 찍던 발 위치를 자동으로: 결과 CSV 의 u, v 를 자동 값으로 바꾸고 원래 값은 label_u, label_v 로 남겨
    judge-shots 에 그대로 넣을 수 있다. 못 찾거나 클로즈업(슈터 박스가 화면 높이의 --max-h 넘음, 실제 KBA 3600.0·4825.0)이면
    u, v 를 비우고 이유(auto_why)를 적는다 — 짐작하지 않는다. 원래 좌표가 있으면 화면 거리(auto_err_px)와 통계를 낸다."""
    from . import detect as DT
    from . import scorecheck as SC

    raw_v = Video(a.video)
    ignore = _graphics_raw(raw_v, 0.0, raw_v.duration or 600.0, a.graphics_box, auto=not a.no_graphics_mask)
    det = DT.Detector(a.model, size=a.size)
    orb, matcher = HG.make_orb(), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    rows = SC.read_csv(a.shots)
    spec = _spec(a.spec)
    team_of = _load_team_colors(a.team_colors) if a.team_colors else None
    img_dir = Path(a.img_dir) if a.img_dir else None
    if img_dir is not None:
        img_dir.mkdir(parents=True, exist_ok=True)
    out, entries = [], []
    for r in rows:
        r2 = dict(r)
        out.append(r2)
        try:
            t = float(r["t_sec"])
        except (KeyError, TypeError, ValueError):
            continue
        if a.skip_ft and str(r.get("zone", "")).upper() == "FT":
            continue
        t0 = time.time()
        r2["label_u"], r2["label_v"] = r.get("u", ""), r.get("v", "")
        if "foot_point" in r:  # 자동 발은 박스 아래 가운데(두 발 사이)라 발끝 표시는 원래 라벨 것
            r2["label_foot_point"], r2["foot_point"] = r.get("foot_point", ""), "mid"
        geo = None
        if a.calib_dir:
            geo = _shot_geometry(a.calib_dir, t, (raw_v.height, raw_v.width), spec, margin=a.court_margin)
        if a.calib_dir and geo is None:  # judge-shots 도 코트를 못 맞춘 화면(클로즈업·전환) — 판정도 못 하므로 찍지 않음
            res = {"shooter": None, "why": "no_calib", "tau": None, "info": {}, "cands": [], "labs": []}
        else:
            res = _auto_shooter(det, raw_v, t, ignore, a, orb, matcher, geo, team_of=team_of, team=r.get("team", ""))
        entries.append({"r": r, "r2": r2, "t": t, "geo": geo, "res": res, "team": r.get("team", ""), "sec": time.time() - t0})
        s0 = res["shooter"]
        print(f"{r.get('time') or t} {r.get('team', '')}: " + (f"{res['why']}" if s0 is not None else f"못 찾음 ({res['why']})")
              + f" [{time.time() - t0:.1f}초]")
    if a.team_color:
        print(_team_pick(entries))
    errs, how = [], {}
    for e in entries:
        r, r2, t, geo, res = e["r"], e["r2"], e["t"], e["geo"], e["res"]
        shooter, why, tau = res["shooter"], res["why"], res["tau"]
        r2.update(res["info"])
        if res.get("team_cls") is not None and shooter is not None:
            c = next((tc for p, tc in zip(res["people"], res["team_cls"]) if p is shooter), None)
            r2["auto_team_match"] = "same" if c == e["team"] else "unknown"
        if shooter is not None and (shooter.box[3] - shooter.box[1]) > a.max_h * raw_v.height:
            shooter, why = None, "closeup"
        how[why] = how.get(why, 0) + 1
        r2.update({"auto_why": why, "auto_release_s": "" if tau is None else tau})
        if shooter is None:
            r2.update({"u": "", "v": "", "auto_score": "", "auto_err_px": ""})
            continue
        fu, fv = shooter.foot
        r2.update({"u": round(fu, 1), "v": round(fv, 1), "auto_score": round(shooter.score, 3)})
        try:
            err = float(np.hypot(fu - float(r["u"]), fv - float(r["v"])))
            r2["auto_err_px"] = round(err, 1)
            errs.append(err)
        except (KeyError, TypeError, ValueError):
            r2["auto_err_px"] = ""
        if img_dir is not None:
            img = raw_v.frame_at(t).copy()
            for c in res["cands"]:
                x0, y0, x1, y1 = map(int, c["det"].box)
                cv2.rectangle(img, (x0, y0), (x1, y1), (255, 128, 0), 1)
            x0, y0, x1, y1 = map(int, shooter.box)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 2)
            cv2.circle(img, (int(fu), int(fv)), 6, (0, 255, 255), 2)
            if r.get("u", "") not in ("", None):
                cv2.circle(img, (int(float(r["u"])), int(float(r["v"]))), 6, (0, 0, 255), 2)
            for _, q in (geo or {}).get("rims", []):
                cv2.circle(img, (int(q[0]), int(q[1])), int(a.rim_tol), (0, 255, 0), 2)
            cv2.putText(img, f"{t:.2f}s {why}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.imwrite(str(img_dir / f"auto_{t:.2f}".replace(".", "_")) + ".jpg", img)
    _write_csv(a.out, out)
    got = sum(1 for e in entries if e["r2"].get("u", "") != "")
    msg = (f"저장: {a.out} (찾음 {got}/{len(entries)}, 방법·이유별 " + ", ".join(f"{k} {v}" for k, v in sorted(how.items()))
           + f", 슛당 {np.mean([e['sec'] for e in entries]) if entries else 0:.1f}초")
    if errs:
        er = np.array(errs)
        msg += f"; 사람이 찍은 자리와 중앙값 {np.median(er):.1f}px, 20px 안 {int((er <= 20).sum())}/{len(er)}, 40px 안 {int((er <= 40).sum())}/{len(er)}"
    print(msg + ")")


def cmd_hidden_lines(a):
    """캘리브레이션 화면(사람이 맞춘 H)에서 화면 안에 있는데도 흰 선이 전혀 안 보이는 코트 라인 자리를 찾아, 규격 JSON 의
    hidden(코트 직사각형)으로 저장한다. 라인 정합 점수·줄 검사에서 그 자리를 빼면 맞는 H 의 점수가 제대로 나온다.
    (실제 KBA D201: 화면 아래 끝에 걸린 가까운 사이드라인·가까운 코너 직선·하프라인 아래쪽이 늘 0~15% — 맞는 H 도 일치율
    0.57~0.67, 줄 검사 10줄 중 5~6줄이라 다시 찾기·consensus 기준을 못 넘었다)
    화면 가장자리 --edge-px 안과 그래픽 자리는 보지 않고, 선수에 잠깐 가린 것과 가르려고 --min-run-m 넘게 이어진 자리만 넣는다.
    캘리브레이션 화면이 한 장뿐인 쪽은 선수가 서 있던 자리도 들어가므로(실제 D201 1290.4s: 왼쪽 아크 윙 5.3m 에 선수 3명),
    골대마다 여러 장을 주고 --min-views 2 로 두 장 넘게 안 보인 자리만 넣는 것이 좋다."""
    spec = _spec(a.spec)
    base = dataclasses.replace(spec, hidden=())
    raw_v = Video(a.video)
    lens = None
    if a.lens:
        from .lens import Lens

        lens = Lens.load(a.lens)
    graphics_raw = _graphics_raw(raw_v, 0.0, raw_v.duration or 600.0, a.graphics_box, auto=not a.no_graphics_mask)
    if lens is not None:
        from .lens import canvas_ignore

        ignore = canvas_ignore(lens, graphics_raw)
    else:
        ignore = graphics_raw
    polys = {n: HG.densify(p, 0.2) for n, p in C.court_polylines(base).items()}
    seen = {n: np.zeros(len(p), int) for n, p in polys.items()}
    hits = {n: np.zeros(len(p), int) for n, p in polys.items()}
    shown = None
    for c in a.calib:
        H, d = _load_calib(c)
        if d.get("t_sec") is None:
            sys.exit(f"{c} 에 t_sec(캘리브레이션한 화면 시각)가 없습니다")
        raw = _anchor_frame(raw_v, d, c)
        dl = d.get("lens") or {}
        own = None
        if dl and abs(float(dl.get("k1", 0.0))) > 1e-9:
            from .lens import Lens, canvas_ignore as _ci

            own = Lens(float(dl["k1"]), int(dl["width"]), int(dl["height"]), int(dl.get("pad", -1)))
        if own is not None:  # 그 화면만의 렌즈로 편 화면에서 맞춘 캘리브레이션 (frame-fit) → 그 편 화면에서 본다
            frame, ign = own.undistort(raw), _ci(own, graphics_raw)
        elif lens is not None:
            H, _ = _calib_on_canvas(H, d, raw, lens, base, ignore)
            frame, ign = lens.undistort(raw), ignore
        else:
            frame, ign = raw, ignore
        h, w = frame.shape[:2]
        m = HG.line_mask(frame) > 0
        if ign is not None:
            m &= ~ign
        dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
        learn = np.zeros((h, w), np.uint8) if ign is None else ign.astype(np.uint8)
        k = 2 * int(a.edge_px) + 1
        learn = cv2.dilate(learn, np.ones((k, k), np.uint8)) > 0  # 그래픽·검정 여백 가장자리 근처는 보지 않음
        for n, pts in polys.items():
            uv = HG.project(H, pts)
            ok = HG._visible(uv, w, h, learn, border=int(a.edge_px))
            ui = np.round(uv[ok]).astype(int)
            seen[n][ok] += 1
            hits[n][ok] += dist[ui[:, 1], ui[:, 0]] <= a.tol
        if shown is None:
            shown = (frame.copy(), H)
    rects, found = [], []
    for n, pts in polys.items():
        miss = np.flatnonzero((seen[n] >= a.min_views) & (hits[n] == 0))
        if not len(miss):
            continue
        runs = np.split(miss, np.flatnonzero(np.diff(miss) > 2) + 1)  # 한 점 빠진 곳은 이어서 본다
        for r in runs:
            seg = pts[r[0]: r[-1] + 1]
            length = float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1))) if len(seg) > 1 else 0.0
            if length < a.min_run_m:
                continue
            found.append((n, length, seg[0], seg[-1]))
            step = max(1, int(round(a.piece_m / 0.2)))
            for i in range(0, len(seg), step):
                q = seg[i: i + step + 1]
                rects.append([round(float(q[:, 0].min() - a.pad_m), 2), round(float(q[:, 1].min() - a.pad_m), 2),
                              round(float(q[:, 0].max() + a.pad_m), 2), round(float(q[:, 1].max() + a.pad_m), 2)])
    for n, length, p0, p1 in found:
        print(f"{n}: ({p0[0]:.1f},{p0[1]:.1f}) ~ ({p1[0]:.1f},{p1[1]:.1f}) {length:.1f}m 안 보임")
    for n in polys:
        if seen[n].any():
            vis = seen[n] > 0
            print(f"  {n}: 화면 안 {int(vis.sum())}점 중 흰 선 {int((hits[n][vis] > 0).sum())}점")
    p = Path(a.spec)
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"base": spec.name}
    d["hidden"] = rects
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {a.out} (안 보이는 자리 {len(found)}곳, 직사각형 {len(rects)}개)")
    if a.image and shown is not None:
        img, H = shown
        hid = dataclasses.replace(base, hidden=tuple(tuple(r) for r in rects))
        for n, pts in polys.items():
            uv = HG.project(H, pts)
            keep = HG.unhidden(hid, pts)
            for i in range(len(pts) - 1):
                col = (0, 255, 255) if keep[i] and keep[i + 1] else (0, 0, 255)  # 노랑 = 점수에 씀, 빨강 = 뺌
                p0, p1 = uv[i], uv[i + 1]
                if np.all(np.isfinite([*p0, *p1])) and max(abs(p0).max(), abs(p1).max()) < 1e5:
                    cv2.line(img, tuple(int(round(x)) for x in p0), tuple(int(round(x)) for x in p1), col, 2)
        Path(a.image).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.image, img)
        print(f"그림: {a.image} (노랑 = 점수에 씀, 빨강 = 안 보여서 뺌)")


def cmd_line_check(a):
    """추적 결과(npz)의 샘플마다 그 H 로 그린 코트 라인이 화면 흰 선과 얼마나 맞는지 (consensus 기준 정하기·틀린 H 찾기 진단).
    줄마다 8px(--tol) 안 30% 이상 겹치면 '맞은 줄'. center_x 는 화면 가운데가 보는 코트 x (하프라인 = 길이/2)."""
    spec = _spec(a.spec)
    v = Video(a.video)
    look = _lookup(a, v)
    tr = look.track
    times, Hs, st = tr["times"], tr["H"], tr["status"].astype(str)
    want = set(a.status.split(",")) if a.status else None
    rows = []
    for i in range(len(times)):
        if (want and st[i] not in want) or not np.all(np.isfinite(Hs[i])):
            continue
        if a.start is not None and times[i] < a.start or a.end is not None and times[i] > a.end:
            continue
        frame = look.undistort(v.frame_at(float(times[i])))
        e = HG.line_evidence(frame, Hs[i], spec, look.ignore, tol=a.tol)
        frac = e["n_good"] / e["n_vis"] if e["n_vis"] else float("nan")
        fd = e["n_good_d"] / e["n_vis_d"] if e["n_vis_d"] else float("nan")
        rows.append({"t_sec": round(float(times[i]), 3), "status": st[i], "n_vis": e["n_vis"], "n_good": e["n_good"],
                     "good_frac": round(frac, 3) if np.isfinite(frac) else "", "cross": e["cross"],
                     "n_vis_d": e["n_vis_d"], "n_good_d": e["n_good_d"],
                     "distinct_frac": round(fd, 3) if np.isfinite(fd) else "",
                     "contradict": int(HG.lines_contradict(frame, Hs[i], spec, look.ignore, frac=a.frac)),
                     "density": round(e["density"], 4), "area": round(e["area"], 3),
                     "center_x": round(e["center_x"], 2) if np.isfinite(e["center_x"]) else ""})
    for s_ in sorted({r["status"] for r in rows}):
        fr = np.array([r["good_frac"] for r in rows if r["status"] == s_ and r["good_frac"] != ""], float)
        fd = np.array([r["distinct_frac"] for r in rows if r["status"] == s_ and r["distinct_frac"] != ""], float)
        nc = sum(r["contradict"] for r in rows if r["status"] == s_)
        if len(fr):
            print(f"{s_}: {len(fr)}개, 맞은 줄 비율 중앙 {np.median(fr):.2f}, 10% {np.percentile(fr, 10):.2f}, "
                  + ", ".join(f"<{q:.2f} {int((fr < q).sum())}개" for q in (0.25, 0.4, 0.5, 0.6))
                  + (f" / 키·아크 줄 맞은 비율 중앙 {np.median(fd):.2f}, <0.5 {int((fd < 0.5).sum())}개" if len(fd) else "")
                  + f" / 흰 선과 어긋남(버릴 것) {nc}개")
    _write_csv(a.out, rows)
    print(f"저장: {a.out} ({len(rows)}개)")


def cmd_overlay(a):
    spec = _spec(a.spec)
    v = Video(a.video)
    look = _lookup(a, v)
    frame = look.undistort(v.frame_at(a.t))  # 렌즈 휨 보정한 추적이면 편 화면에 그린다
    H = look.at(a.t)
    if a.pred and look.track is not None and "H_pred" in look.track.files:
        # 진단: 좌표를 못 낸 샘플(coast)에서 추적기가 화면 이동으로 예측하던 위치를 빨간 선으로 그린다
        i = int(np.argmin(np.abs(look.track["times"] - a.t)))
        Hp = look.track["H_pred"][i]
        if np.all(np.isfinite(Hp)):
            HG.draw_court(frame, Hp, spec, (0, 0, 255), 1)
            print(f"예측 위치(빨강): {look.track['times'][i]:.2f}s 상태 {look.track['status'][i]} 라인 일치율 "
                  f"{float(look.track['line_score'][i]):.2f} 줄 {tuple(int(x) for x in look.track['support'][i])}")
        if H is None:
            cv2.imwrite(a.out, frame)
            print(f"저장: {a.out} (확인된 좌표 없음, 예측 위치만)")
            return
    if H is None:
        sys.exit("이 시각의 코트 변환이 없습니다 (화면 전환 구간일 수 있음).")
    if a.refine:
        H, sc = HG.refine_homography(frame, H, spec, ignore=look.ignore)
        print(f"라인 정합 일치율 {sc:.2f}")
    HG.draw_court(frame, H, spec, (0, 255, 255), 2)
    cv2.imwrite(a.out, frame)
    print(f"저장: {a.out}")


def _lookup(a, video=None) -> "_CourtLookup":
    """추적 결과·캘리브레이션 + 그래픽 자리(추적에 저장된 것 ∪ --graphics-box, 영상이 있고 추적에 없으면 자동으로 찾음)."""
    look = _CourtLookup(a.calib, a.track)
    if video is not None:
        auto = look.ignore is None and not getattr(a, "no_graphics_mask", False)
        look.add_graphics(_graphics_raw(video, 0.0, video.duration or 600.0, getattr(a, "graphics_box", None), auto=auto))
    return look


def cmd_shot(a):
    """원본 화면에서 찍은 발 위치(--u --v) 하나를 판정. --video 를 주면 그 화면에 보이는 3점 라인으로 보정하고(click-shots 와 같음),
    추적 결과에 그 프레임 좌표가 없으면 앞뒤 정상 화면에서 화면 이동으로 이어 온다. 렌즈 휨 보정이 있으면 편 화면에서 판정한다."""
    spec = _spec(a.spec)
    v = Video(a.video) if a.video else None
    look = _lookup(a, v)
    t = a.t or 0.0
    call, info, (u, vv) = _judge(look, v, t, a.u, a.v, spec, side=a.side, window=a.window, max_cam_px=a.max_cam_px,
                                 off_court_m=a.off_court_m, one_way_s=a.one_way_s, foot=a.foot)
    if call is None:
        sys.exit("코트 변환이 없습니다 (" + json.dumps(info, ensure_ascii=False) + ")")
    out = call.as_dict()
    out.update(info)
    if look.lens is not None:
        out["canvas_uv"] = [round(u, 1), round(vv, 1)]
    print(json.dumps(out, ensure_ascii=False, indent=2))


def cmd_rejudge(a):
    """click-shots CSV 의 발 위치(원본 화면 u, v)를 지금 코드로 모두 다시 판정 → CSV. 자유투 표시와 사람 라인 판정(line_call)은 지킨다.
    court_points = 코트만으로 낸 점수(사람 판정 전), points = score-check 가 쓰는 점수."""
    from . import scorecheck as SC

    spec = _spec(a.spec)
    v = Video(a.video)
    look = _lookup(a, v)
    rows = SC.read_csv(a.shots)
    out = []
    n_none = 0
    for r in rows:
        r2 = dict(r)
        try:
            t, u, vv = float(r["t_sec"]), float(r["u"]), float(r["v"])
        except (KeyError, TypeError, ValueError):
            out.append(r2)
            continue
        side = r.get("side") if r.get("side") in ("left", "right") else a.side
        foot = r.get("foot_point") if r.get("foot_point") in ("mid", "toe") else "mid"
        call, info, _ = _judge(look, v, t, u, vv, spec, side=side, window=a.window, max_cam_px=a.max_cam_px,
                               off_court_m=a.off_court_m, one_way_s=a.one_way_s, foot=foot)
        is_ft = str(r.get("zone", "")).upper() == "FT"
        for k in _CALL_KEYS + ("court_points", "h_source", "h_gap_s", "h_agree_m", "h_votes", "h_cam_px", "h_reject"):
            r2.pop(k, None)  # 예전 판정 값이 남지 않게 (좌표 없음이면 빈칸)
        if call is None:
            n_none += 1
            r2.update({k: "" for k in _CALL_KEYS + ("court_points",)})
            if side:
                r2["side"] = side
        else:
            r2.update(call.as_dict())
            r2["court_points"] = call.points
        r2.update(info)
        if r.get("line_call") in ("on", "behind") and call is not None:
            r2["points"] = 2 if r["line_call"] == "on" else 3
        if is_ft:
            r2.update({"points": 1, "zone": "FT", "zone_kr": "자유투"})
        out.append(r2)
        print(f"{r.get('time') or t} {r.get('team', '')} {r.get('result', '')}: "
              + (f"{r2['points']}점 {r2.get('zone_kr', '')} 라인까지 {r2.get('margin_m', '')}m"
                 + (" 라인근처" if str(r2.get("near_line")) == "True" else "") if call is not None else "좌표 없음")
              + f"  [{info['h_source']}" + (f", {info['h_gap_s']}s" if info["h_gap_s"] != "" else "")
              + (f", 두 길 차이 {info['h_agree_m']}m" if info["h_agree_m"] != "" else "")
              + (f", 카메라 {info['h_cam_px']}px" if info.get("h_cam_px", "") != "" else "")
              + (f", 버림: {info['h_reject']}" if info.get("h_reject") else "") + "]")
    keys = list(dict.fromkeys(k for r in out for k in r))
    _write_csv(a.out, [{k: r.get(k, "") for k in keys} for r in out])
    src = {}
    for r in out:
        src[r.get("h_source", "")] = src.get(r.get("h_source", ""), 0) + 1
    print(f"저장: {a.out} ({len(out)}개, 좌표 없음 {n_none}개, 코트 변환 출처 {src})")


def cmd_click_shots(a):
    spec = _spec(a.spec)
    v = Video(a.video)
    look = _lookup(a, v)
    rows = []
    if Path(a.out).exists():
        with open(a.out, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    t = a.start
    playing = False
    team = "home"
    point = None
    call = None
    jersey = ""
    ft = False  # 자유투 모드 (f 로 켜고 끔)
    replay = False  # 리플레이 화면에서 찍은 슛 (r 로 켜고 끔)
    line_call = ""  # 라인 근처 슛을 사람이 확대 화면에서 본 판정: "on"(라인 밟음·안쪽 → 2점) / "behind"(라인 뒤 → 3점)
    clicks: list[tuple] = []  # 같은 슛을 여러 번 찍은 것 [(H, u, v)] — Shift+클릭으로 추가
    state = {"click": None, "add": False}
    h_cache: dict = {}
    win = "click-shots"
    cv2.namedWindow(win)
    s = 1.0

    def on_mouse(ev, x, y, flags, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)
            state["add"] = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)

    def court_at(t, frame):
        """이 프레임의 코트 변환. 추적 샘플(예: 0.2초 간격) 사이 프레임이면 카메라가 그새 움직였을 수 있어
        가장 가까운 샘플의 H 를 이 프레임의 흰 라인에 다시 맞춘다."""
        key = round(t, 3)
        if key not in h_cache:
            H, dt = look.nearest(t)
            if H is not None and abs(dt) > 0.5 / v.fps:
                Hr, sc = HG.refine_homography(frame, H, spec, ignore=look.ignore)
                if sc >= 0.3:
                    H = Hr
            h_cache.clear()
            h_cache[key] = H
        return h_cache[key]

    cv2.setMouseCallback(win, on_mouse)
    print(__SHOTS_HELP)
    if look.lens is not None:
        print(f"렌즈 휨을 편 화면으로 보여 줍니다 (k1={look.lens.k1:+.3f}). CSV 의 u, v 는 원본 화면 좌표로 저장합니다.")
    frame_at = lambda tt: look.undistort(v.frame_at(tt))  # noqa: E731
    frame = frame_at(t)
    while True:
        if playing:
            t += 1.0 / v.fps * 2
            ok, frame = v.cap.read()
            ok2 = v.cap.grab()
            if not (ok and ok2):
                playing = False
            else:
                frame = look.undistort(frame)
        H = court_at(t, frame)
        if state["click"] is not None:
            u, vv = state["click"][0] / s, state["click"][1] / s
            point = (u, vv)
            if not (state["add"] and clicks):
                clicks = []
                line_call = ""
            state["click"] = None
            playing = False
            if H is not None:
                # 이 프레임에 보이는 3점 라인에 맞춰 보정하도록 화면도 같이 넘긴다
                clicks.append((H.copy(), u, vv, frame.copy()))
                call = (HG.classify_clicks(clicks, spec, side=a.side, ignore=look.ignore) if len(clicks) > 1
                        else HG.classify_click(H, u, vv, spec, side=a.side, frame=frame, ignore=look.ignore))
            else:
                call = None
        view = frame.copy()
        if H is not None:
            HG.draw_court(view, H, spec, (0, 255, 255), 2)
            if point is not None:
                # 3점 라인 띠(바깥·안쪽 가장자리): 발끝이 이 띠에 조금이라도 닿으면 2점
                edges = C.three_line_edges(spec)
                for k in ("L_outer", "L_inner", "R_outer", "R_inner"):
                    q = HG.project(H, HG.densify(edges[k], 0.05)).astype(np.int32)
                    cv2.polylines(view, [q], False, (255, 0, 255), 1, cv2.LINE_AA)
        zoom = None
        if point is not None:
            col = (0, 255, 0) if (call and call.points == 3) else (255, 160, 0)
            # 확대 보기: 찍은 자리 주변을 4배로 키워 발과 라인이 닿았는지 본다 (점 찍기 전 그림에서)
            px, py, r = int(point[0]), int(point[1]), 30
            hh, ww = view.shape[:2]
            if r <= px < ww - r and r <= py < hh - r:
                zoom = cv2.resize(view[py - r:py + r, px - r:px + r], (8 * r, 8 * r), interpolation=cv2.INTER_NEAREST)
                cv2.drawMarker(zoom, (4 * r, 4 * r), col, cv2.MARKER_CROSS, 24, 1)
            cv2.circle(view, (px, py), 7, col, -1)
        view, s = _fit_window(view)
        if zoom is not None and view.shape[0] > zoom.shape[0] + 100 and view.shape[1] > zoom.shape[1]:
            view[100:100 + zoom.shape[0], view.shape[1] - zoom.shape[1]:] = zoom
        info = (f"{fmt_time(t)}  team={team}  no={jersey or '-'}  shots={len(rows)}" + ("  [FREE THROW]" if ft else "")
                + ("  [REPLAY]" if replay else "") + (f"  avg of {len(clicks)} clicks" if len(clicks) > 1 else ""))
        if line_call:
            info += "  [LINE: " + ("ON/INSIDE -> 2PT" if line_call == "on" else "BEHIND -> 3PT") + "]"
        if H is None:
            info += "  [NO COURT - recalibrate]"
        _put(view, info, (10, 28), 0.65, (0, 255, 255))
        if call:
            txt = (f"{call.points}PT {call.zone}  dist {call.dist_to_rim:.2f}m  toe-to-line {call.margin:+.2f}m"
                   + ("  ON LINE" if call.on_line else "") + ("  NEAR LINE!" if call.near_line else "")
                   + (f"  [line snap {call.line_snap_px:+.1f}px]" if call.line_snap_px is not None
                      else ("  [LINE BLOCKED by graphics/edge]" if call.line_hidden else "  [line hidden: H only]")))
            _put(view, txt, (10, 58), 0.65, (0, 255, 0) if call.points == 3 else (255, 200, 0))
            if call.ft_spot and not ft:
                _put(view, "FT spot: press f if this is a free throw", (10, 88), 0.6, (0, 200, 255))
            elif call.near_line:
                _put(view, "NEAR LINE: Shift+click again to average, or look at zoom: i = foot on/inside line (2PT), o = behind (3PT)",
                     (10, 88), 0.6, (0, 200, 255))
        cv2.imshow(win, view)
        key = cv2.waitKey(1 if playing else 30) & 0xFF
        if key == ord(" "):
            playing = not playing
            if playing:
                v.cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * v.fps))
        elif key in (ord("a"), ord("d"), ord("j"), ord("l")):
            t = max(0.0, t + {ord("a"): -1, ord("d"): 1, ord("j"): -5, ord("l"): 5}[key])
            frame = frame_at(t)
            point, call, clicks = None, None, []
        elif key == ord(","):
            t = max(0.0, t - 1 / v.fps)
            frame = frame_at(t)
        elif key == ord("."):
            t += 1 / v.fps
            frame = frame_at(t)
        elif key == ord("t"):
            team = "away" if team == "home" else "home"
        elif key == ord("f"):
            ft = not ft
        elif key == ord("r"):
            replay = not replay
        elif key in (ord("i"), ord("o")) and call is not None and not ft:
            # 라인 근처: 확대 화면에서 발이 3점 라인을 밟았는지(또는 안쪽) 사람이 본 판정. 라인을 밟으면 2점 (FIBA)
            line_call = "" if line_call == ("on" if key == ord("i") else "behind") else ("on" if key == ord("i") else "behind")
        elif ord("0") <= key <= ord("9"):
            jersey = (jersey + chr(key))[-3:]
        elif key in (8, 127):  # Backspace
            jersey = ""
        elif key in (ord("m"), ord("x")) and point is not None:
            ur, vr = look.to_raw(point[0], point[1])  # 원본 화면 좌표로 저장 (렌즈 보정 여부와 상관없이 같은 기준)
            row = {"t_sec": round(t, 2), "time": fmt_time(t), "team": team, "no": jersey, "result": "MADE" if key == ord("m") else "MISSED",
                   "u": round(ur, 1), "v": round(vr, 1)}
            row.update(call.as_dict() if call else {"points": "", "zone": "", "zone_kr": "", "near_line": ""})
            row.update({"replay": replay, "clicks": len(clicks), "line_call": line_call})
            if line_call and call is not None:
                row["points"] = 2 if line_call == "on" else 3
            if ft:
                row.update({"points": 1, "zone": "FT", "zone_kr": "자유투"})
            rows.append(row)
            _write_csv(a.out, rows)
            print(f"기록: {row['time']} {team} #{jersey or '?'} {row['result']} {row.get('points')}점 {row.get('zone_kr')}")
            point, call, jersey, clicks, line_call = None, None, "", [], ""
        elif key == ord("z") and rows:
            print(f"삭제: {rows.pop()}")
            _write_csv(a.out, rows)
        elif key == ord("q") or key == 27:
            break
    cv2.destroyAllWindows()
    _write_csv(a.out, rows)
    print(f"저장: {a.out} ({len(rows)}개)")


__SHOTS_HELP = """
슛 위치 기록 (슛 라벨링 + 3점 라인 판정 확인)
  space 재생/멈춤   a/d ±1초   j/l ±5초   ,/. 한 프레임
  릴리스 순간 슈터의 두 발 가운데를 클릭 → 화면에 2점/3점과 '림 쪽 발끝 ~ 3점 라인 바깥 가장자리' 거리가 뜹니다
    (발끝은 두 발 가운데에서 0.14m 앞으로 계산. 분홍 두 줄 = 3점 라인 띠, 발끝이 조금이라도 닿으면 2점)
    발 근처에 보이는 칠해진 3점 라인에 맞춰 자동 보정합니다 (line snap). 수비수에 가려 안 보이면 'line hidden' 으로 표시
  숫자키로 슈터 등번호 입력 (Backspace 지우기, 모르면 비워 둠)
  m 성공으로 저장   x 실패로 저장   t 홈/원정(스코어버그 왼쪽/오른쪽 팀) 전환   z 마지막 기록 삭제   q 종료
  f 자유투 모드 켜기/끄기 (켜 있으면 1점·자유투로 저장, 자유투가 끝나면 다시 f 로 끄기)
  NEAR LINE 이 뜨면: , . 로 한두 프레임 옮겨 Shift+클릭으로 같은 발을 더 찍으면 평균해서 다시 판정 (오른쪽 위 확대 보기 참고)
    그래도 라인에 딱 걸쳐 있으면 확대 보기로 직접 판정: i = 발이 3점 라인을 밟았거나 안쪽(2점), o = 두 발 모두 라인 뒤(3점)
    (다시 누르면 취소. 라인 위에 선 발은 위치 계산만으로는 2·3점이 갈리지 않는다)
  r 리플레이 표시 켜기/끄기 (본 화면에서 못 본 슛을 리플레이에서 찍을 때. 점수 변화와 짝지을 때 뒤로 더 넓게 찾음)
"""


# ---------------------------------------------------------------- compare
def cmd_compare(a):
    from . import compare as CP
    from .records import load_records

    rec = load_records(a.records)
    events = CP.read_csv(a.score_events) if a.score_events else None
    shots = CP.read_csv(a.shots) if a.shots else None
    if events is None and shots is None:
        sys.exit("--score-events 나 --shots 중 하나는 있어야 비교할 수 있습니다.")
    games = [g.strip() for g in a.game.split(",") if g.strip()]
    all_zones = []
    for gid in games:
        lih = None
        if a.left_team:
            g = rec.games[gid]
            lih = a.left_team == g.home if a.left_team in (g.home, g.away) else None
        rep = CP.compare_game(rec, gid, events, shots, left_is_home=lih, start=a.start, end=a.end)
        print("\n".join(CP.summary_lines(rep)))
        out = a.out if len(games) == 1 else str(Path(a.out).with_name(f"{Path(a.out).stem}_{gid}{Path(a.out).suffix}"))
        CP.write_report(rep, out)
        print(f"저장: {out}\n")
        all_zones += rep.zones
    if a.apply_zones and all_zones:
        n = CP.apply_zones(a.records, a.apply_zones, all_zones)
        print(f"3점 구역 {n}칸을 채운 기록지 사본 저장: {a.apply_zones} (원본은 그대로)")


def cmd_score_check(a):
    from . import scorecheck as SC

    res = SC.check(SC.read_csv(a.score_events), SC.read_csv(a.shots), max_lag=a.max_lag, start=a.start, end=a.end)
    sm = res.summary()
    print("코트로 계산한 득점 vs 스코어버그 (정답)")
    for k, v in sm.items():
        print(f"  {k}: {v}")
    _write_csv(a.out, res.rows())
    print(f"저장: {a.out}")


def cmd_check_records(a):
    from .records import load_records, sanity_issues

    rec = load_records(a.records)
    issues = sanity_issues(rec)
    print(f"경기 {len(rec.games)}개, 선수-경기 기록 {len(rec.box)}줄, 3점 시도 체크리스트 {len(rec.threes)}줄")
    for i in issues:
        print(f"  {i['경기ID']:<6} {i['팀']:<8} {i['내용']}")
    print(f"확인할 항목 {len(issues)}개")


def cmd_bench(a):
    from .bench import run

    res = run(a.out, a.seconds, a.seed, a.step)
    print(f"[벤치] 어려운 합성 중계 {a.seconds:.0f}초 (seed {a.seed}) → 결과 폴더 {a.out}")
    print(f"  점수 변화: {res['점수 변화']}")
    print(f"  코트 추적: {res['코트 추적']}")
    print("  코트로 계산한 점수 vs 점수판:")
    for k, v in res["코트로 계산한 점수 vs 점수판"].items():
        print(f"    {k}: {v['일치']}/{v['점수판 변화']} 일치, 틀린 조합 {v['점수 비교']}")


def cmd_demo(a):
    from .demo import run

    res = run(a.out, a.seconds)
    print(f"[데모] 합성 영상 {a.seconds:.0f}초로 전체 흐름 점검 → 결과 폴더 {a.out}")
    for k in ("점수 변화", "코트 추적", "슛 판정"):
        print(f"  {k}: {res[k]}")
    for s in res["슛 판정 상세"]:
        print(f"    {'O' if s['맞음'] else 'X'} {s['상황']}: 정답 {s['정답']} / 판정 {s['판정']}")
    print(f"  걸린 시간(초): {res['걸린 시간(초)']}")
    print(f"  40분 경기 예상(분): {res['40분 경기 예상(분)']}")
    print(f"  확인용 그림: {Path(a.out) / 'overlay_grid.png'}")


# ---------------------------------------------------------------- main
SPEC_HELP = "코트 규격: FIBA, NBA 또는 체육관별 규격 JSON 경로 (예: {\"base\": \"FIBA\", \"three_radius\": 6.25})"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gtt", description="GARBAGE TIME tracker: 스코어버그 인식 + 코트 라인 기반 2점/3점 판정")
    sp = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        q = sp.add_parser(name, help=help_, description=help_)
        q.set_defaults(fn=fn)
        return q

    q = add("grab", cmd_grab, "영상의 한 프레임을 이미지로 저장")
    q.add_argument("--video", required=True)
    q.add_argument("--t", type=float, required=True, help="초")
    q.add_argument("--out", required=True)

    q = add("scorebug-setup", cmd_scorebug_setup, "스코어버그 점수 영역(ROI) 지정")
    q.add_argument("--video", required=True)
    q.add_argument("--t", type=float, default=600)
    q.add_argument("--out", default="configs/scorebug.json")
    q.add_argument("--home", default="HOME", help="왼쪽(홈) 팀 이름")
    q.add_argument("--away", default="AWAY", help="오른쪽(원정) 팀 이름")
    q.add_argument("--with-clock", action="store_true")

    q = add("scorebug-learn", cmd_scorebug_learn, "화면을 보며 점수를 입력해 숫자 글꼴 템플릿 등록")
    q.add_argument("--video", required=True)
    q.add_argument("--config", default="configs/scorebug.json")
    q.add_argument("--templates", default="configs/digits.npz")
    q.add_argument("--times", help="쉼표로 구분한 초 (예: 300,900,1500)")
    q.add_argument("--n", type=int, default=12, help="--times 가 없을 때 고르게 뽑을 개수")

    q = add("scorebug-read", cmd_scorebug_read, "영상 전체의 점수 변화 이벤트 추출 → CSV")
    q.add_argument("--video", required=True)
    q.add_argument("--config", default="configs/scorebug.json")
    q.add_argument("--templates", default="configs/digits.npz")
    q.add_argument("--step", type=float, default=0.5, help="몇 초마다 읽을지")
    q.add_argument("--start", type=float, default=0.0)
    q.add_argument("--end", type=float, default=None)
    q.add_argument("--stable-n", type=int, default=3)
    q.add_argument("--min-conf", type=float, default=0.0, help="판독 신뢰도가 이보다 낮으면 그 화면은 버림 (KBA: 0.3)")
    q.add_argument("--out", default="out/score_events.csv")
    q.add_argument("--raw", default=None, help="프레임별 판독값 CSV (디버그용)")

    q = add("clock-track", cmd_clock_track, "스코어버그 경기 시계가 가는지/멈췄는지 기록 (자유투 단서, 숫자는 안 읽음)")
    q.add_argument("--video", required=True)
    q.add_argument("--roi", default=None, help="경기 시계 칸 x,y,w,h (--ref-size 기준). 없으면 --config 의 rois.clock")
    q.add_argument("--ref-size", default="1280x720")
    q.add_argument("--config", default="configs/scorebug.json")
    q.add_argument("--step", type=float, default=0.5)
    q.add_argument("--gap", type=float, default=1.0, help="몇 초 앞 화면과 비교할지 (시계가 가면 1초에 숫자가 반드시 바뀜)")
    q.add_argument("--change-frac", type=float, default=0.01, help="바뀐 화소가 시계 칸의 이 비율 이상이면 감 (합성: 멈춤 0, 감 0.022~)")
    q.add_argument("--ink-min", type=float, default=0.03,
                   help="칸이 보이는 화면으로 칠 밝은 화소(160 이상) 비율 하한. 어두운 바탕에 흰 숫자(경기 시계) 0.03~0.6, "
                        "밝은 금색 바탕(KBA 샷클록 [1010,618,52,36])은 0.7~0.95")
    q.add_argument("--ink-max", type=float, default=0.6)
    q.add_argument("--start", type=float, default=0.0)
    q.add_argument("--end", type=float, default=None)
    q.add_argument("--out", default="out/clock.csv")

    q = add("shot-moment", cmd_shot_moment, "야투 득점마다 공이 들어간 순간·슛 시각 짐작 (샷클록 감→멈춤, 경기 시계는 감)")
    q.add_argument("--game-clock", required=True, help="경기 시계 칸 clock-track CSV")
    q.add_argument("--shot-clock", required=True, help="샷클록 칸 clock-track CSV (clock-track --roi 샷클록 칸)")
    q.add_argument("--events", required=True, help="득점 CSV (점수판이 바뀐 시각 열)")
    q.add_argument("--time-col", default="t_sec", help="점수판이 바뀐 시각 열")
    q.add_argument("--ft-col", default=None, help="이 열이 FT 인 줄은 건너뜀 (예: ft_guess 또는 zone)")
    q.add_argument("--label-col", default=None, help="사람이 찍은 슛 시각 열 (있으면 차이)")
    q.add_argument("--min-lag", type=float, default=2.0, help="점수판은 샷클록 멈춘 뒤 최소 몇 초 늦게 바뀌나 (KBA D201 로 정함, 2.9 면 나빠짐)")
    q.add_argument("--max-lag", type=float, default=25.0, help="최대 (KBA 24.6)")
    q.add_argument("--gap", type=float, default=1.0, help="clock-track --gap 과 같게")
    q.add_argument("--flight-s", type=float, default=2.0,
                   help="슛 시각 = 샷클록이 멈춘 순간 - 이 초 (KBA D201 로 정함: 공이 림까지 ~1초 + 샷클록 되돌리는 조작 ~1초)")
    q.add_argument("--hold", type=float, default=1.0, help="샷클록 멈춤이 이 초 넘게 이어진 것만 (0.5초 가짜 멈춤 빼기)")
    q.add_argument("--both-stop", action="store_true", help="경기 시계가 간 것이 없으면 둘 다 멈춘 것도 (4쿼터 마지막 2분, 파울과 헷갈림)")
    q.add_argument("--out", default="out/shot_moment.csv")

    q = add("gate", cmd_gate, "확실할 때만 답하기: 자동 판정 CSV 에 문턱값을 걸어 답함/넘김 (값은 한 경기로 정하고 다른 경기로 시험)")
    q.add_argument("--judged", required=True, help="자동 발로 판정한 judge-shots CSV (auto-foot 열 포함)")
    q.add_argument("--ft-col", default=None, help="이 열이 FT 인 줄은 자유투로 1점 답함 (예: ft_guess)")
    q.add_argument("--truth-col", default=None, help="정답 점수 열(점수판 점수 차) — 있으면 맞음/틀림을 셈")
    q.add_argument("--need-why", default=None, help="auto_why 가 이 중 하나일 때만 (쉼표, 예: flight3d)")
    q.add_argument("--need-team", default=None, help="auto_team_match 가 이 중 하나일 때만 (예: same)")
    q.add_argument("--max-perp", type=float, default=None, help="auto_ray_perp_m 이 이 m 이하일 때만")
    q.add_argument("--max-z-off", type=float, default=None, help="|auto_ball_z_m - --z-ref| 가 이 m 이하일 때만")
    q.add_argument("--z-ref", type=float, default=2.2)
    q.add_argument("--max-3d-px", type=float, default=None, help="auto_3d_px 가 이 px 이하일 때만")
    q.add_argument("--min-flight-pts", type=float, default=None, help="auto_flight_pts 가 이 이상일 때만")
    q.add_argument("--min-votes", type=float, default=None, help="ff_votes(없으면 h_votes)가 이 이상일 때만")
    q.add_argument("--min-ff-score", type=float, default=None, help="ff_score(화면 일치율)가 이 이상일 때만")
    q.add_argument("--max-made-lag", type=float, default=None, help="made_lag(샷클록 멈춤→점수판) 가 이 초 이하일 때만")
    q.add_argument("--min-margin", type=float, default=None, help="|margin_m| 이 이 m 이상일 때만 (라인 가까우면 넘김)")
    q.add_argument("--min-margin3", type=float, default=None, help="3점이라고 답하려면 margin_m 이 이 m 이상")
    q.add_argument("--out", default="out/gated.csv")

    q = add("ft-guess", cmd_ft_guess, "득점마다 경기 시계로 자유투/야투 가르기 (점수 차 안 봄)")
    q.add_argument("--clock", required=True, help="clock-track 결과 CSV")
    q.add_argument("--events", required=True, help="득점 CSV (점수판이 바뀐 시각 열 필요)")
    q.add_argument("--time-col", default="t_sec", help="점수판이 바뀐 시각 열")
    q.add_argument("--shot-col", default=None, help="사람이 찍은 슛 순간 열 (있으면 그때 시계 상태도 적음)")
    q.add_argument("--min-lag", type=float, default=3.0, help="점수판은 실제 득점보다 최소 몇 초 늦게 바뀌나")
    q.add_argument("--max-lag", type=float, default=20.0)
    q.add_argument("--hold", type=float, default=4.0, help="그 앞 몇 초 동안 멈춰 있어야 자유투로 볼지 (실제 KBA D201 로 정함)")
    q.add_argument("--out", default="out/ft_guess.csv")

    q = add("calibrate", cmd_calibrate, "코트 랜드마크를 클릭해 화면↔코트 변환 저장")
    q.add_argument("--video")
    q.add_argument("--image")
    q.add_argument("--t", type=float, default=600)
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--out", default="configs/calib.json")
    q.add_argument("--refine", action="store_true", help="흰 라인 픽셀에 자동으로 더 맞춤")
    q.add_argument("--fresh", action="store_true", help="기존 점 무시하고 새로 찍기")

    q = add("calib-edit", cmd_calib_edit, "흰 선 위에 선을 그어(또는 노란 선을 끌어) 캘리브레이션 고치기")
    q.add_argument("--video", required=True)
    q.add_argument("--calib", required=True, help="고칠 캘리브레이션 JSON")
    q.add_argument("--t", type=float, default=None, help="화면 시각 (기본: 캘리브레이션의 t_sec)")
    q.add_argument("--lens", default=None, help="lens-fit 결과 JSON. 주면 렌즈 휨을 편 화면에서 고치고 그 화면 H 로 저장")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--out", default=None, help="저장 파일 (기본: --calib 덮어쓰기, 처음 한 번 .bak.json 백업)")

    q = add("track-court", cmd_track_court, "팬·줌 카메라를 따라 프레임별 코트 변환 계산")
    q.add_argument("--video", required=True)
    q.add_argument("--calib", action="append", default=None,
                   help="캘리브레이션 JSON. 여러 번 주면 첫 번째에서 시작하고 나머지(예: 반대쪽 골대 화면)는 다시 찾기 기준으로 씀")
    q.add_argument("--min-score", type=float, default=0.65, help="라인 일치율이 이보다 낮으면 좌표를 내지 않음")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--start", type=float, default=None)
    q.add_argument("--end", type=float, default=None)
    q.add_argument("--step", type=float, default=0.2)
    q.add_argument("--refine-every", type=int, default=1)
    q.add_argument("--recover-score", type=float, default=0.7, help="놓친 뒤 다시 찾은 화면을 받는 라인 일치율")
    q.add_argument("--reloc-every", type=int, default=5, help="좌표를 못 내는(coast) 샘플이 이만큼 이어질 때마다 기준 화면과 다시 맞춰 봄")
    q.add_argument("--bridge", type=float, default=4.0,
                   help="좌표를 못 낸 구간이 이 초 이하이고 앞뒤가 정상이면, 양쪽에서 화면 이동으로 따라와 서로 맞을 때만 메움 (0 = 끔)")
    q.add_argument("--lens", default=None, help="lens-fit 결과 JSON. 주면 렌즈 휨을 편 화면에서 추적·판정 (화면 가장자리 정확도)")
    q.add_argument("--no-graphics-mask", action="store_true", help="방송 그래픽 자리를 라인 정합에서 빼지 않음 (비교용)")
    q.add_argument("--lost-every", type=int, default=1,
                   help="5샘플 넘게 연달아 놓쳐 있으면 이 샘플마다만 다시 찾기 (1 = 매번). 클로즈업·광고가 잦은 다중 카메라 중계에서 3 정도로 빠르게")
    q.add_argument("--around", default=None,
                   help="슛 CSV(t_sec). 주면 경기 전체 대신 슛마다 앞 --before 초 ~ 뒤 --after 초만 추적해 npz 하나로 합침")
    q.add_argument("--before", type=float, default=20.0, help="--around: 슛 앞 몇 초부터 추적")
    q.add_argument("--after", type=float, default=5.0, help="--around: 슛 뒤 몇 초까지 추적")
    q.add_argument("--max-cam-px", type=float, default=0.0,
                   help="consensus 로 받을 H 가 캘리브레이션 화면들의 카메라 자리에서 돌리기·당기기로 이 px 안으로 흉내 나야 함 "
                        "(0 = 끔, 기본. 실제 영상에서 맞는 H 도 10~28px 이라 아직 진단용)")
    q.add_argument("--consensus-line-frac", type=float, default=0.25,
                   help="코트 안에 흰 선이 보이는데 consensus H 로 그린 줄 가운데 이 비율 미만만 흰 선(8px 안)과 겹치면 버림")
    q.add_argument("--consensus-max-shift-m", type=float, default=7.0,
                   help="좌표 없이 화면 이동으로 따라가는 중(coast)에 consensus H 가 화면의 같은 자리를 따라온 예측과 코트에서 "
                        "이 m 넘게 다른 곳으로 보면 버림 (반대쪽 골대 착각; 0 = 끔)")
    q.add_argument("--no-consensus", dest="consensus", action="store_false",
                   help="라인으로 확인 못 한 화면을 '서로 다른 시각의 기준 화면 둘 이상이 같은 자리' 로 받지 않음 (비교용)")
    q.add_argument("--graphics-box", action="append", default=None,
                   help="방송 그래픽 자리 원본 화면 x,y,w,h (여러 번) 또는 {\"boxes\": [[x,y,w,h]...], \"reference_size\": [w,h]} JSON. 라인으로 쓰지 않고 가려진 것으로 봄")
    q.add_argument("--out", default="out/court_track.npz")

    q = add("lens-fit", cmd_lens_fit, "캘리브레이션 화면들로 렌즈 휨(k1)을 재서 저장 → track-court --lens")
    q.add_argument("--video", required=True)
    q.add_argument("--calib", action="append", required=True, help="t_sec 가 있는 캘리브레이션 JSON (여러 번, 양쪽 골대 화면 권장)")
    q.add_argument("--track", default=None, help="(선택) 추적 결과에서 라인이 잘 맞은 화면을 더 씀")
    q.add_argument("--n-extra", type=int, default=8)
    q.add_argument("--min-score", type=float, default=0.8)
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--graphics-box", action="append", default=None,
                   help="방송 그래픽 자리 원본 화면 x,y,w,h (여러 번) 또는 {\"boxes\": [[x,y,w,h]...], \"reference_size\": [w,h]} JSON. 라인으로 쓰지 않고 가려진 것으로 봄")
    q.add_argument("--out", default="configs/lens.json")

    q = add("cam-check", cmd_cam_check, "추적 결과의 H 가 캘리브레이션 카메라 자리와 맞는지 (비틀린 H 찾기)")
    q.add_argument("--track", required=True)
    q.add_argument("--video", default=None, help="카메라 자리 검사 전에 만든 npz 면 화면 크기를 알기 위해 필요")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--max-cam-px", type=float, default=8.0)
    q.add_argument("--out", default=None, help="샘플별 CSV (t_sec, status, cam_px)")

    q = add("frame-fit", cmd_frame_fit, "화면마다 렌즈 휨 k1 을 따로 찾아 코트 H 를 맞춤 (줌 렌즈, 기준 캘리브레이션에서 옮겨 옴)")
    q.add_argument("--video", required=True)
    q.add_argument("--calib", action="append", required=True, help="기준 캘리브레이션 JSON (t_sec 필요, 여러 번)")
    q.add_argument("--lens", default=None, help="기준 캘리브레이션에 lens 가 없을 때 그 화면을 펼 렌즈 JSON")
    q.add_argument("--t", type=float, action="append", required=True, help="맞출 화면 시각 (여러 번)")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--k-min", type=float, default=-0.40)
    q.add_argument("--k-max", type=float, default=0.0)
    q.add_argument("--k-step", type=float, default=0.02)
    q.add_argument("--wide-px", type=float, default=24.0, help="12px 창 정합이 0.8 에 못 미치면 이 창으로도")
    q.add_argument("--agree-m", type=float, default=0.3, help="두 후보가 코트를 이 m(중앙값) 안으로 같게 보면 같은 자리")
    q.add_argument("--side", choices=["left", "right"], default=None,
                   help="화면의 골대 쪽. 주면 다른 쪽 골대만 보이는 기준 화면은 쓰지 않음")
    q.add_argument("--min-score", type=float, default=0.65, help="투표에 넣을 후보의 최소 일치율")
    q.add_argument("--graphics-box", action="append", default=None, help="방송 그래픽 자리 원본 화면 x,y,w,h 또는 JSON")
    q.add_argument("--no-graphics-mask", action="store_true")
    q.add_argument("--out-dir", required=True)

    q = add("spec-fit", cmd_spec_fit, "캘리브레이션 화면에서 칠한 라인에 가장 잘 맞는 규격 값(3점 반지름 등)을 잼")
    q.add_argument("--video", required=True)
    q.add_argument("--calib", action="append", required=True, help="t_sec 가 있는 캘리브레이션 JSON (여러 번)")
    q.add_argument("--lens", default=None, help="캘리브레이션에 lens 가 없을 때 펼 렌즈 JSON")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--param", action="append", required=True,
                   help="이름=시작:끝:간격 (three_radius, three_corner_from_sideline, rim_from_baseline, key_width, key_length)")
    q.add_argument("--tol", type=float, default=2.0, help="흰 선 가운데 이 px 안이면 맞음 (비율 표시용)")
    q.add_argument("--cap-px", type=float, default=10.0, help="흰 선 가운데를 찾는 창 (이보다 멀면 이 값)")
    q.add_argument("--refine", action="store_true", help="값마다 H 를 그 규격으로 다시 맞춘 뒤 잼")
    q.add_argument("--keep-h", action="store_true", help="3점 줄 값도 캘리브레이션 H 그대로 잼 (기본은 3점 줄 빼고 다시 맞춘 H)")
    q.add_argument("--calib-out", default=None, help="고친 규격으로 캘리브레이션 H 를 다시 맞춰 이 폴더에 같은 이름으로 저장")
    q.add_argument("--joint", action="store_true",
                   help="--param 들을 따로가 아니라 모든 조합으로 함께 잼 (예: 3점 반지름 × 림 위치 — 아크 가운데가 림이 아닐 수 있음)")
    q.add_argument("--graphics-box", action="append", default=None, help="방송 그래픽 자리 원본 화면 x,y,w,h 또는 JSON")
    q.add_argument("--no-graphics-mask", action="store_true")
    q.add_argument("--out", default=None, help="가장 잘 맞는 값으로 고친 규격 JSON")

    q = add("calib-points", cmd_calib_points, "랜드마크 화소 좌표(--pt)로 화면 하나의 코트 H 를 만듦 (창 없이, 주 카메라가 아닌 화면용)")
    q.add_argument("--video", required=True)
    q.add_argument("--t", type=float, required=True)
    q.add_argument("--pt", action="append", required=True,
                   help="이름=u,v (랜드마크 이름, 예 L_ft_bot=640,360) 또는 x,y=u,v (코트 m). 원본 화면 좌표. 4개 이상")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--k1", type=float, default=None, help="렌즈 휨을 정해 줄 때 (0 = 휨 없음). 안 주면 --k-min~--k-max 에서 찾음")
    q.add_argument("--k-min", type=float, default=-0.40)
    q.add_argument("--k-max", type=float, default=0.0)
    q.add_argument("--k-step", type=float, default=0.02)
    q.add_argument("--refine", action="store_true", help="흰 선에 다시 맞춤 (찍은 점에서 --max-point-px 안에 남을 때만)")
    q.add_argument("--max-point-px", type=float, default=6.0)
    q.add_argument("--wide-px", type=float, default=24.0)
    q.add_argument("--graphics-box", action="append", default=None, help="방송 그래픽 자리 원본 화면 x,y,w,h 또는 JSON")
    q.add_argument("--no-graphics-mask", action="store_true")
    q.add_argument("--image", default=None, help="겹친 그림 (기본: --out 과 같은 이름 .jpg)")
    q.add_argument("--out", required=True)

    q = add("judge-shots", cmd_judge_shots, "슛마다 그 화면에서 frame-fit 으로 코트를 맞춰 판정 (추적 없이, 끊겨도 이어서)")
    q.add_argument("--shots", required=True, help="click-shots 결과 CSV (t_sec, u, v 필요, 원본 화면 좌표)")
    q.add_argument("--video", required=True)
    q.add_argument("--calib", action="append", required=True, help="기준 캘리브레이션 JSON (t_sec 필요, 여러 번, 양쪽 골대)")
    q.add_argument("--lens", default=None, help="기준 캘리브레이션에 lens 가 없을 때 그 화면을 펼 렌즈 JSON")
    q.add_argument("--side", choices=["left", "right"], default=None, help="CSV 에 side 가 없을 때 공격 방향 림")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--k-min", type=float, default=-0.40)
    q.add_argument("--k-max", type=float, default=0.0)
    q.add_argument("--k-step", type=float, default=0.02)
    q.add_argument("--wide-px", type=float, default=24.0)
    q.add_argument("--agree-m", type=float, default=0.3)
    q.add_argument("--min-score", type=float, default=0.65)
    q.add_argument("--graphics-box", action="append", default=None, help="방송 그래픽 자리 원본 화면 x,y,w,h 또는 JSON")
    q.add_argument("--no-graphics-mask", action="store_true")
    q.add_argument("--min-votes", type=int, default=2, help="같은 자리로 모인 기준 화면이 이보다 적으면 옆 화면에서 맞춰 옮겨 옴")
    q.add_argument("--near-s", type=float, default=1.0, help="옆 화면을 슛 시각 앞뒤 몇 초까지 볼지 (0 = 안 봄)")
    q.add_argument("--near-step", type=float, default=0.5)
    q.add_argument("--near-below", type=float, default=0.0,
                   help="슛 화면 일치율이 이보다 낮으면 옆 화면들에서 맞춘 H 가 슛 화면에서 같은 자리로 모일 때 그것으로 바꿈 (0 = 안 함)")
    q.add_argument("--near-gain", type=float, default=0.1, help="--near-below: 옆 화면 일치율이 슛 화면보다 이만큼 높아야 씀")
    q.add_argument("--near-agree", type=int, default=2, help="--near-below: 같은 자리로 모여야 하는 옆 화면(서로 다른 시각) 수")
    q.add_argument("--near-foot-m", type=float, default=0.15,
                   help="--near-below: 발 자리를 이 m 넘게 다르게 보면 다른 자리 (화면 전체 중앙값 --agree-m 과 함께)")
    q.add_argument("--img-dir", default=None, help="슛마다 겹친 그림(발 자리 빨간 원)과 그 화면 캘리브레이션 JSON")
    q.add_argument("--redo", action="store_true", help="--out 에 이미 있는 슛도 다시")
    q.add_argument("--no-motion", action="store_true", help="슛 앞 2초 화면 움직임(pre_motion, 자유투 단서)을 재지 않음")
    q.add_argument("--calib-only", action="store_true",
                   help="발(u, v)이 없는 야투 줄도 그 화면 코트만 맞춰 --img-dir 에 shot_<t>.json 저장 (auto-foot --calib-dir 용, 판정 없음)")
    q.add_argument("--out", default="out/shots_judged.csv")

    q = add("auto-foot", cmd_auto_foot, "슛 시각 화면에서 공을 든 사람의 발 자리를 자동으로 찍기 (YOLOX ONNX, CPU)")
    q.add_argument("--shots", required=True, help="t_sec 가 있는 슛 CSV (u, v 가 있으면 비교용으로 label_u/v 에 남김)")
    q.add_argument("--video", required=True)
    q.add_argument("--model", required=True, help="YOLOX COCO ONNX (예: yolox_s.onnx, 입력 640)")
    q.add_argument("--size", type=int, default=640, help="모델 입력 크기 (yolox_s 640, tiny·nano 416)")
    q.add_argument("--conf", type=float, default=0.3)
    q.add_argument("--ball-conf", type=float, default=0.05, help="공 후보 문턱 (낮게 잡고 색·신발·길로 거름)")
    q.add_argument("--flight-s", type=float, default=1.5, help="슛 시각 뒤 몇 초까지 날아가는 공을 볼지")
    q.add_argument("--flight-step", type=float, default=0.1, help="날아가는 공을 볼 화면 간격(초)")
    q.add_argument("--flight-tol", type=float, default=10.0, help="공 길(2차 곡선)에서 이 px 안이면 같은 공")
    q.add_argument("--max-h", type=float, default=0.6, help="슈터 박스가 화면 높이의 이 비율보다 크면 클로즈업 → 안 찍음"
                   " (실제 KBA: 0.4 는 정상 슛 3개도 버림)")
    q.add_argument("--calib-dir", default=None,
                   help="judge-shots --img-dir (슛마다 shot_<t>.json 캘리브레이션): 림 주변 원본 해상도로 공 찾기, 공 길은 림을 지나야,"
                        " 코트 밖 사람 빼기. 그 슛 JSON 이 없으면 no_calib")
    q.add_argument("--spec", default="FIBA", help="림 자리·코트 크기 (--calib-dir 과 함께). " + SPEC_HELP)
    q.add_argument("--crop", type=int, default=640, help="--calib-dir: 림 주변 자르기 크기 px (모델 입력과 같게, 0 이면 화면 통째로)")
    q.add_argument("--rim-tol", type=float, default=20.0, help="--calib-dir: 공 길이 림 자리 이 px 안을 지나야")
    q.add_argument("--need-rim", action="store_true", help="--calib-dir: 화면에 림이 없으면 공 길을 보지 않음 (no_rim_in_view)")
    q.add_argument("--court-margin", type=float, default=1.0, help="--calib-dir: 발이 코트 밖 이 m 넘는 사람은 슈터 후보에서 뺌")
    q.add_argument("--hold-fallback", action="store_true", help="공 길을 못 맞추면 슛 화면 한 장에서 공 든 사람 (정확도 낮음)")
    q.add_argument("--fit3d-px", type=float, default=8.0, help="--calib-dir: 3D 공 길(림·중력) 화면 오차가 이 px 안이면 3D 로 슈터 고름")
    q.add_argument("--team-colors", default=None,
                   help="team-colors JSON (teams 를 채운 것): 상대 팀(team 열이 아닌 팀) 유니폼 색이 분명한 사람은 후보에서 뺌")
    q.add_argument("--team-strict", action="store_true", help="--team-colors: 득점 팀 색인 사람만 후보 (이름 없는 묶음도 뺌)")
    q.add_argument("--no-motion-balls", action="store_true", help="움직이는 주황 덩어리(모델 없이)를 공 후보로 더하지 않음")
    q.add_argument("--max-speed", type=float, default=13.0,
                   help="--calib-dir: 3D 공 길의 림에서 빠르기 상한 m/s (실제 슛 3~9, KBA 가짜 길 46·67)")
    q.add_argument("--pre-s", type=float, default=0.3, help="슛 시각 몇 초 앞부터 공을 볼지 (샷클록으로 짐작한 슛 시각이면 1.5)")
    q.add_argument("--repick-s", type=float, default=0.3,
                   help="공이 손을 떠난 시각 짐작이 슛 시각과 이 초 넘게 다르면 그 화면 사람들로 다시 고름 (0 이면 안 함)")
    q.add_argument("--back", type=float, default=0.6, help="2D 공 길을 처음 잡힌 때부터 거꾸로 몇 초까지 따라갈지")
    q.add_argument("--team-color", action="store_true",
                   help="--calib-dir: 유니폼 가슴 색을 두 묶음으로 나눠 팀(team 열)마다 3D 로 고른 슈터 다수결로 팀 색을 정하고, 득점 팀 후보만")
    q.add_argument("--skip-ft", action="store_true", help="자유투(zone FT)는 건너뜀")
    q.add_argument("--graphics-box", action="append", default=None)
    q.add_argument("--no-graphics-mask", action="store_true")
    q.add_argument("--img-dir", default=None, help="슛마다 검출 박스·자동 발(노랑)·사람이 찍은 발(빨강) 그림")
    q.add_argument("--out", default="out/shots_auto_foot.csv")

    q = add("team-colors", cmd_team_colors, "경기 하나의 유니폼 색 묶음 (auto-foot --team-colors 용, 그림 보고 teams 에 팀 이름 적기)")
    q.add_argument("--shots", required=True)
    q.add_argument("--video", required=True)
    q.add_argument("--model", required=True)
    q.add_argument("--size", type=int, default=640)
    q.add_argument("--conf", type=float, default=0.3)
    q.add_argument("--calib-dir", default=None, help="있으면 코트 안 사람만 (judge-shots --img-dir)")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--court-margin", type=float, default=1.0)
    q.add_argument("--k", type=int, default=3, help="묶음 수 (두 팀 + 심판)")
    q.add_argument("--graphics-box", action="append", default=None)
    q.add_argument("--no-graphics-mask", action="store_true")
    q.add_argument("--sheet", default=None, help="묶음마다 가슴 조각을 붙인 그림")
    q.add_argument("--out", default="out/team_colors.json")

    q = add("hidden-lines", cmd_hidden_lines, "캘리브레이션 화면에서 늘 안 보이는 코트 라인 자리를 찾아 규격 JSON 의 hidden 으로 저장")
    q.add_argument("--video", required=True)
    q.add_argument("--calib", action="append", required=True, help="t_sec 가 있는 캘리브레이션 JSON (여러 번, 양쪽 골대 화면)")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--lens", default=None, help="lens-fit 결과 JSON (캘리브레이션을 편 화면으로 옮겨서 봄)")
    q.add_argument("--tol", type=float, default=4.0, help="이 px 안에 흰 선이 있으면 보임")
    q.add_argument("--edge-px", type=float, default=30.0, help="화면·그래픽·검정 여백 가장자리 이 px 안은 보지 않음")
    q.add_argument("--min-run-m", type=float, default=2.0, help="이보다 길게 이어져 안 보이는 자리만 (선수에 잠깐 가린 것 빼기)")
    q.add_argument("--min-views", type=int, default=1,
                   help="이 장수 넘게 화면 안에 있었는데 한 번도 흰 선이 안 보인 자리만 (골대마다 여러 장 주고 2 권장)")
    q.add_argument("--piece-m", type=float, default=1.0, help="안 보이는 자리를 이 길이 조각의 직사각형으로 저장")
    q.add_argument("--pad-m", type=float, default=0.15, help="직사각형 여유 (m)")
    q.add_argument("--graphics-box", action="append", default=None,
                   help="방송 그래픽 자리 원본 화면 x,y,w,h (여러 번) 또는 JSON")
    q.add_argument("--no-graphics-mask", action="store_true")
    q.add_argument("--image", default=None, help="첫 캘리브레이션 화면에 쓸 줄(노랑)·뺀 줄(빨강)을 그린 그림")
    q.add_argument("--out", required=True, help="저장할 규격 JSON (원래 --spec 내용 + hidden)")

    q = add("line-check", cmd_line_check, "추적 결과의 H 마다 코트 라인이 화면 흰 선과 얼마나 맞는지 (consensus 기준 진단)")
    q.add_argument("--track", required=True)
    q.add_argument("--video", required=True)
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--status", default="consensus", help="볼 상태 (쉼표로 여러 개, 빈칸 = 모두)")
    q.add_argument("--start", type=float, default=None)
    q.add_argument("--end", type=float, default=None)
    q.add_argument("--tol", type=float, default=8.0)
    q.add_argument("--frac", type=float, default=0.25, help="contradict 열: track-court --consensus-line-frac 와 같은 기준")
    q.add_argument("--graphics-box", action="append", default=None,
                   help="방송 그래픽 자리 원본 화면 x,y,w,h (여러 번) 또는 {\"boxes\": [[x,y,w,h]...], \"reference_size\": [w,h]} JSON. 라인으로 쓰지 않고 가려진 것으로 봄")
    q.add_argument("--no-graphics-mask", action="store_true")
    q.add_argument("--out", default="out/line_check.csv")
    q.set_defaults(calib=None)

    q = add("overlay", cmd_overlay, "코트 라인을 영상 프레임에 겹쳐 그려 확인")
    q.add_argument("--video", required=True)
    q.add_argument("--t", type=float, required=True)
    q.add_argument("--calib")
    q.add_argument("--track")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--refine", action="store_true")
    q.add_argument("--pred", action="store_true", help="진단: 추적기가 예측하던 위치(좌표 못 낸 구간 포함)를 빨간 선으로 같이 그림")
    q.add_argument("--graphics-box", action="append", default=None,
                   help="방송 그래픽 자리 원본 화면 x,y,w,h (여러 번) 또는 {\"boxes\": [[x,y,w,h]...], \"reference_size\": [w,h]} JSON. 라인으로 쓰지 않고 가려진 것으로 봄")
    q.add_argument("--no-graphics-mask", action="store_true")
    q.add_argument("--out", default="out/overlay.png")

    q = add("shot", cmd_shot, "화면 좌표(슈터 발) 하나로 2점/3점 판정")
    q.add_argument("--video", default=None, help="주면 그 시각 화면의 3점 라인으로 보정 (click-shots 와 같은 판정)")
    q.add_argument("--u", type=float, required=True)
    q.add_argument("--v", type=float, required=True)
    q.add_argument("--t", type=float, default=None)
    q.add_argument("--calib")
    q.add_argument("--track")
    q.add_argument("--side", choices=["left", "right"], default=None, help="공격 방향 림. 모르면 가까운 림")
    q.add_argument("--foot", choices=["mid", "toe"], default="mid", help="찍은 점: mid = 두 발 가운데, toe = 라인 쪽 발끝")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--window", type=float, default=8.0, help="그 프레임 좌표가 없을 때 앞뒤 몇 초 안의 정상 화면에서 이어 올지")
    q.add_argument("--max-cam-px", type=float, default=0.0, help="rejudge 와 같음 (0 = 끔)")
    q.add_argument("--off-court-m", type=float, default=1.0, help="rejudge 와 같음")
    q.add_argument("--one-way-s", type=float, default=3.0, help="rejudge 와 같음")
    q.add_argument("--graphics-box", action="append", default=None,
                   help="방송 그래픽 자리 원본 화면 x,y,w,h (여러 번) 또는 {\"boxes\": [[x,y,w,h]...], \"reference_size\": [w,h]} JSON. 라인으로 쓰지 않고 가려진 것으로 봄")
    q.add_argument("--no-graphics-mask", action="store_true")

    q = add("click-shots", cmd_click_shots, "영상을 보며 슛 위치를 클릭해 기록 (2점/3점 자동 판정)")
    q.add_argument("--video", required=True)
    q.add_argument("--calib")
    q.add_argument("--track")
    q.add_argument("--start", type=float, default=0.0)
    q.add_argument("--side", choices=["left", "right"], default=None)
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--graphics-box", action="append", default=None,
                   help="방송 그래픽 자리 원본 화면 x,y,w,h (여러 번) 또는 {\"boxes\": [[x,y,w,h]...], \"reference_size\": [w,h]} JSON. 라인으로 쓰지 않고 가려진 것으로 봄")
    q.add_argument("--no-graphics-mask", action="store_true")
    q.add_argument("--out", default="out/shots.csv")

    q = add("rejudge", cmd_rejudge, "click-shots CSV 의 발 위치를 지금 코드로 모두 다시 판정 (좌표 없는 프레임은 앞뒤 화면에서 이어 옴)")
    q.add_argument("--shots", required=True, help="click-shots 결과 CSV (t_sec, u, v 필요)")
    q.add_argument("--video", required=True)
    q.add_argument("--track")
    q.add_argument("--calib")
    q.add_argument("--side", choices=["left", "right"], default=None, help="CSV 에 side 가 없을 때 공격 방향 림")
    q.add_argument("--spec", default="FIBA", help=SPEC_HELP)
    q.add_argument("--window", type=float, default=8.0)
    q.add_argument("--max-cam-px", type=float, default=0.0,
                   help="캘리브레이션 카메라 자리에서 돌리기·당기기로 이 px 안으로 흉내 나지 않는 H 는 버리고 다음 출처로 (0 = 끔, 기본)")
    q.add_argument("--off-court-m", type=float, default=1.0, help="발 자리가 코트 밖으로 이 m 넘게 나가면 그 H 는 버림")
    q.add_argument("--one-way-s", type=float, default=3.0,
                   help="다른 출처가 다 안 될 때, 이 초 안의 한쪽 정상 샘플에서 화면 이동으로 따라온 H 를 키·아크가 슛 화면 흰 선과 맞으면 씀 (0 = 끔)")
    q.add_argument("--graphics-box", action="append", default=None,
                   help="방송 그래픽 자리 원본 화면 x,y,w,h (여러 번) 또는 {\"boxes\": [[x,y,w,h]...], \"reference_size\": [w,h]} JSON. 라인으로 쓰지 않고 가려진 것으로 봄")
    q.add_argument("--no-graphics-mask", action="store_true")
    q.add_argument("--out", default="out/shots_rejudged.csv")

    q = add("check-records", cmd_check_records, "기록지 엑셀의 이상한 값 점검 (득점 합계, 리바운드, 성공>시도 등)")
    q.add_argument("--records", required=True)

    q = add("compare", cmd_compare, "자동 기록을 D3 기록지 엑셀과 경기 단위로 비교 → 엑셀 보고서")
    q.add_argument("--records", required=True, help="기록지 엑셀 (예: 'D3 기록지_1R-11R.xlsx')")
    q.add_argument("--game", required=True, help="경기ID. 여러 개면 쉼표로 (예: D101,D102)")
    q.add_argument("--score-events", help="scorebug-read 결과 CSV (하루치 여러 경기여도 됨)")
    q.add_argument("--shots", help="click-shots 결과 CSV")
    q.add_argument("--left-team", help="스코어버그 왼쪽 팀 이름. 생략하면 최종 스코어로 자동 판단")
    q.add_argument("--start", type=float, default=None, help="이 시각(초) 이후 기록만 사용")
    q.add_argument("--end", type=float, default=None)
    q.add_argument("--out", default="out/compare.xlsx")
    q.add_argument("--apply-zones", help="3점 구역 제안을 채운 기록지 사본 저장 경로 (원본은 수정 안 함)")

    q = add("score-check", cmd_score_check, "코트(슛 위치)로 정한 자유투/2점/3점이 스코어버그 점수 변화와 맞는지 측정")
    q.add_argument("--score-events", required=True, help="scorebug-read 결과 CSV (정답)")
    q.add_argument("--shots", required=True, help="click-shots 결과 CSV (또는 자동 슛 검출 결과)")
    q.add_argument("--max-lag", type=float, default=20.0, help="슛 뒤 스코어버그가 바뀌기까지 최대 몇 초 (실제 중계에서 16초 지연도 있었음)")
    q.add_argument("--start", type=float, default=None)
    q.add_argument("--end", type=float, default=None)
    q.add_argument("--out", default="out/score_check.csv")

    q = add("demo", cmd_demo, "영상 없이 합성 중계로 전체 흐름 점검 (설치 확인용)")
    q.add_argument("--out", default="out/demo")
    q.add_argument("--seconds", type=float, default=60.0)

    q = add("bench", cmd_bench, "어려운 합성 중계(빠른 팬·리플레이·로고·자유투)로 정확도 측정")
    q.add_argument("--out", default="out/bench")
    q.add_argument("--seconds", type=float, default=90.0)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--step", type=float, default=0.5)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    if getattr(a, "calib", None) is None and getattr(a, "track", None) is None and a.cmd in ("overlay", "shot", "click-shots", "rejudge"):
        sys.exit("--calib 또는 --track 중 하나가 필요합니다.")
    a.fn(a)


if __name__ == "__main__":
    main()
