import csv

import cv2
import numpy as np

from gtt import cli
from gtt import detect as DT


def _fake_out(size, boxes):
    """YOLOX 출력 (1, N, 85) 만들기: boxes = [(cls, score, cx, cy, w, h) 입력 화면 px]."""
    grids = []
    for s in (8, 16, 32):
        n = size // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids += [(x, y, s) for x, y in np.stack((xv, yv), 2).reshape(-1, 2)]
    o = np.zeros((len(grids), 85), np.float32)
    for c, sc, cx, cy, w, h in boxes:
        i = next(k for k, (x, y, s) in enumerate(grids) if s == 16 and x == int(cx // 16) and y == int(cy // 16))
        x, y, s = grids[i]
        o[i, :4] = [cx / s - x, cy / s - y, np.log(w / s), np.log(h / s)]
        o[i, 4], o[i, 5 + c] = 1.0, sc
    return o[None]


def test_yolox_decode_back_to_original_frame():
    """YOLOX 출력(격자 기준 좌표, 물체·클래스 점수)을 원본 화면 박스로 푼다 (입력은 비율 유지로 줄인 화면)."""
    img = np.zeros((720, 1280, 3), np.uint8)
    x, r = DT.preprocess(img, 640)
    assert x.shape == (1, 3, 640, 640) and abs(r - 0.5) < 1e-9 and x[0, 0, 500, 10] == 114  # 아래 빈칸은 114
    out = _fake_out(640, [(DT.PERSON, 0.9, 200.0, 150.0, 40.0, 100.0), (DT.BALL, 0.5, 210.0, 95.0, 8.0, 8.0)])
    dets = DT.decode(out, 640, r, conf=0.3)
    p = next(d for d in dets if d.cls == DT.PERSON)
    assert np.allclose(p.box, (360, 200, 440, 400), atol=0.5) and abs(p.score - 0.9) < 1e-6
    assert np.allclose(p.foot, (400, 400), atol=0.5)
    assert any(d.cls == DT.BALL for d in dets)


def test_pick_shooter_holds_ball():
    """공이 박스 안(또는 머리 위)인 사람을 슈터로. 공이 없거나 아무도 안 들고 있으면 짐작하지 않는다."""
    a = DT.Det(DT.PERSON, 0.9, (100, 100, 140, 200))
    b = DT.Det(DT.PERSON, 0.9, (300, 120, 340, 220))
    ball_up = DT.Det(DT.BALL, 0.4, (115, 75, 125, 85))  # 머리 위 (키의 25%)
    s, ball, why = DT.pick_shooter([a, b, ball_up])
    assert s is a and why == "ball_in_box"
    assert DT.pick_shooter([a, b])[2] == "no_ball"
    far = DT.Det(DT.BALL, 0.4, (600, 300, 610, 310))
    assert DT.pick_shooter([a, b, far])[0] is None
    # 방송 그래픽 자리에 발이 있는 사람은 뺀다
    ign = np.zeros((720, 1280), bool)
    ign[190:210, 90:150] = True
    assert DT.pick_shooter([a, b, ball_up], ignore=ign)[0] is None


def _flight(s):
    """시험용 공 길: s=0 에 (125, 140)에서 떠나 s=0.8 에 림 (500, 100)."""
    return 125 + 468.75 * s, 140 - 290 * s + 300 * s * s


A = DT.Det(DT.PERSON, 0.8, (100, 150, 130, 230))  # 슈터
B = DT.Det(DT.PERSON, 0.8, (150, 140, 180, 220))  # 슈터 앞에서 손을 뻗은 수비


def test_ball_candidates_drop_shoes_graphics_and_off_colour():
    """공 검출 중 신발(사람 박스 아래 30%), 방송 그래픽 자리, 농구공 색(주황·갈색)이 아닌 것(로고·흰 신발)은 뺀다."""
    frame = np.full((360, 640, 3), 90, np.uint8)
    orange, white = (0, 128, 255), (255, 255, 255)
    for (x, y), col in (((300, 100), orange), ((400, 100), white), ((120, 190), orange), ((500, 300), orange)):
        cv2.circle(frame, (x, y), 6, col, -1)
    p = DT.Det(DT.PERSON, 0.9, (100, 100, 140, 200))
    balls = [DT.Det(DT.BALL, 0.2, (x - 6, y - 6, x + 6, y + 6)) for x, y in ((300, 100), (400, 100), (120, 190), (500, 300))]
    ign = np.zeros((360, 640), bool)
    ign[290:310, 490:510] = True
    got = DT.ball_candidates([p] + balls, frame, ign)
    assert [b.center for b in got] == [(300, 100)]
    assert len(DT.ball_candidates([p] + balls, frame, None, color=False)) == 3  # 색을 안 보면 흰 것도, 그래픽 자리도 남음


def test_flight_fit_and_release_shooter_behind_defender():
    """흩어진 공 후보(엉뚱한 점 섞임)에서 날아가는 공 길을 맞추고, 길을 거꾸로 따라가 공이 손을 떠난 사람을 고른다.
    손을 뻗은 수비가 먼저 걸려도 그 뒤 이어서 걸리는 슈터가 답 (gap=0 이면 수비에서 멈춰 틀림)."""
    rng = np.random.default_rng(1)
    pts = [(s, *(np.array(_flight(s)) + rng.uniform(-1, 1, 2))) for s in np.arange(0.2, 0.85, 0.1)]
    pts += [(s, 400.0, 300.0) for s in (0.0, 0.3, 0.6, 1.0)]  # 로고처럼 가만히 있는 것
    pts += [(s, 500.0, 100 + 60 * (s - 0.8) / 0.1) for s in (0.9, 1.0, 1.1, 1.2)]  # 그물 지나 떨어지는 공
    cx, cy, inl = DT.flight_fit(pts)
    assert len(inl) == 7 and abs(cy[0] - 300) < 15 and abs(cx[1] - 468.75) < 15
    t_first = min(pts[i][0] for i in inl)
    shooter, tau = DT.release_shooter([A, B], cx, cy, t_first)
    assert shooter is A and abs(tau) <= 0.05
    assert DT.release_shooter([A, B], cx, cy, t_first, gap=0.0)[0] is B
    assert DT.flight_fit([(s, 400.0, 300.0) for s in (0.0, 0.1, 0.2, 0.3, 0.4)]) is None  # 안 움직이면 공 길 아님


def _scene_video(path):
    """10fps 6초. 0~3초: 슈터 A·수비 B, 1.0초 슛 공이 1.2~1.8초 날아가 림, 1.9~2.2초 떨어짐. 3~4.5초: 클로즈업(큰 사람이
    공을 듦). 4.5초~: 공 없음. 장면은 왼쪽 위 칸 밝기로 표시, 배경은 특징점이 잡히는 고정 무늬(카메라 고정)."""
    rng = np.random.default_rng(0)
    bg = cv2.resize(rng.integers(0, 256, (45, 80), dtype=np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST)
    bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    for i in range(60):
        t = i / 10
        f = bg.copy()
        scene = 0 if t < 3.0 else (1 if t < 4.5 else 2)
        f[:16, :16] = (0, 128, 255)[scene]
        s = round(t - 1.0, 3)
        if 0.2 <= s <= 0.8:
            cv2.circle(f, tuple(int(round(v)) for v in _flight(s)), 6, (0, 128, 255), -1)
        elif 0.9 <= s <= 1.2:
            cv2.circle(f, (500, int(round(100 + 60 * (s - 0.8) / 0.1))), 6, (0, 128, 255), -1)
        if scene == 1:
            cv2.circle(f, (265, 60), 8, (0, 128, 255), -1)
        w.write(f)
    w.release()


class _SceneDet:
    """가짜 검출기: 공 = 화면의 주황 덩어리, 사람 = 장면 표시에 따라."""

    def __init__(self, path, size=640):
        pass

    def __call__(self, img, conf=0.3, ball_conf=0.1):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (5, 120, 120), (25, 255, 255))
        m[:20, :20] = 0
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        out = [DT.Det(DT.BALL, 0.2, (float(x), float(y), float(x + bw), float(y + bh)))
               for x, y, bw, bh, area in st[1:] if area >= 20]
        g = float(img[2:14, 2:14].mean())
        if 60 <= g <= 190:
            return out + [DT.Det(DT.PERSON, 0.9, (200, 40, 330, 330))]
        return out + [A, B]


def test_auto_foot_follows_ball_flight_back_to_shooter(tmp_path, capsys, monkeypatch):
    """날아가는 공의 길을 거꾸로 따라가 슈터(수비 아님)의 발을 u, v 로, 원래 값은 label_u/v, 차이는 auto_err_px.
    클로즈업(슈터 박스가 화면 높이의 0.4 넘음)·공 없음은 빈칸과 이유, 영상 끝을 넘는 슛도 멈추지 않는다."""
    video = tmp_path / "v.avi"
    _scene_video(video)
    monkeypatch.setattr(DT, "Detector", _SceneDet)
    shots = tmp_path / "shots.csv"
    with open(shots, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["t_sec", "u", "v", "team", "zone"])
        wr.writeheader()
        wr.writerow({"t_sec": 1.0, "u": 118, "v": 228, "team": "home", "zone": ""})
        wr.writerow({"t_sec": 3.2, "u": 260, "v": 330, "team": "away", "zone": ""})
        wr.writerow({"t_sec": 5.0, "u": 300, "v": 200, "team": "away", "zone": ""})
        wr.writerow({"t_sec": 5.5, "u": "", "v": "", "team": "away", "zone": "FT"})
    out = tmp_path / "auto.csv"
    cli.main(["auto-foot", "--shots", str(shots), "--video", str(video), "--model", "x.onnx", "--no-graphics-mask",
              "--skip-ft", "--hold-fallback", "--out", str(out)])
    txt = capsys.readouterr().out
    rows = list(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert rows[0]["auto_why"] == "flight" and (float(rows[0]["u"]), float(rows[0]["v"])) == (115.0, 230.0), txt
    assert rows[0]["label_u"] == "118" and float(rows[0]["auto_err_px"]) == 3.6 and abs(float(rows[0]["auto_release_s"])) <= 0.1
    assert int(rows[0]["auto_flight_pts"]) >= 7 and int(rows[0]["auto_ball_pts"]) >= 11 and rows[0]["auto_people"] == "2"
    assert rows[1]["u"] == "" and rows[1]["auto_why"] == "closeup", txt
    assert rows[2]["u"] == "" and rows[2]["auto_why"] == "no_flight/no_ball", txt
    assert rows[3].get("auto_why", "") == "" and rows[3]["zone"] == "FT"
    assert "찾음 1/3" in txt


def test_flight_fit_must_pass_the_rim():
    """들어간 슛의 공 길은 림을 지난다: 점이 더 많은 엉뚱한 길(패스)이 있어도 림을 지나는 길을 고른다."""
    shot = [(s, *_flight(s)) for s in np.arange(0.2, 0.85, 0.1)]  # (500, 100) 림으로
    pass_ = [(s, 300 + 300 * s, 250 - 200 * s + 150 * s * s) for s in np.arange(0.0, 1.25, 0.1)]  # 13개, 림 근처 안 감
    cx, cy, inl = DT.flight_fit(shot + pass_)
    assert len(inl) == 13  # 림을 안 보면 점이 많은 패스
    cx, cy, inl = DT.flight_fit(shot + pass_, through=[(500.0, 100.0)])
    assert set(range(7)) <= set(inl) and len(inl) <= 8  # 두 길이 엇갈리는 점 하나는 겹칠 수 있음
    tau, d = DT.pass_time(cx, cy, (500.0, 100.0), 0.1, 1.3)
    assert abs(tau - 0.8) < 0.1 and d < 20
    tau, d = DT.pass_time(np.polyfit([0.2, 0.5, 0.8], [_flight(s)[0] for s in (0.2, 0.5, 0.8)], 2),
                          np.polyfit([0.2, 0.5, 0.8], [_flight(s)[1] for s in (0.2, 0.5, 0.8)], 2), (500.0, 100.0), 0.1, 1.3)
    assert abs(tau - 0.8) < 0.01 and d < 1
    assert DT.flight_fit(pass_, through=[(500.0, 100.0)]) is None
    # 붉은 쪽 공 색(색상 0~3)도 공
    f = np.full((50, 50, 3), 90, np.uint8)
    cv2.circle(f, (25, 25), 8, (0, 10, 200), -1)
    assert DT.ball_like(f, DT.Det(DT.BALL, 0.3, (17, 17, 33, 33)))


def test_auto_foot_with_court_fit_crops_around_rim(tmp_path, capsys, monkeypatch):
    """judge-shots 가 남긴 슛 화면 캘리브레이션(--calib-dir)이 있으면: 림 자리를 카메라로 찍어 그 주변만 원본 해상도로 잘라
    공을 찾고, 림을 지나는 공 길만 쓰고, 코트 밖 사람은 빼고, 림을 지난 시각(auto_rim_s)도 적는다. 캘리브레이션 없는 슛은 no_calib."""
    import json

    from gtt import camera as CAM
    from gtt.court import FIBA
    from test_camera import _cam

    W, Hh = 640, 360
    K, R, tvec, H = _cam(f=700.0, pos=(14.0, -9.0, 7.5), look=(5.0, 7.5, 0.0), w=W, h=Hh)

    def proj(x, y, z):
        q = K @ (R @ np.array([x, y, z]) + tvec)
        return q[:2] / q[2]

    rim = proj(FIBA.rim_from_baseline, 7.5, 3.05)

    def ball3d(s):  # 슛: (6.0, 7.5, 2.4) 에서 0.9초 뒤 림
        T = 0.9
        x = 6.0 + (FIBA.rim_from_baseline - 6.0) * s / T
        vz = (3.05 - 2.4 + 4.9 * T * T) / T
        return proj(x, 7.5, 2.4 + vz * s - 4.9 * s * s)

    def person(x, y):
        fu, fv = proj(x, y, 0.0)
        hu, hv = proj(x, y, 1.95)
        hgt = fv - hv
        return DT.Det(DT.PERSON, 0.9, (fu - 0.18 * hgt, hv, fu + 0.18 * hgt, fv))

    A2, B2, D2 = person(6.0, 7.5), person(3.0, 4.0), person(5.1, 7.7)  # D2: 슈터 0.9m 앞에서 손 뻗은 수비 (화면에서 겹침)
    C2 = DT.Det(DT.PERSON, 0.9, (40.0, 250.0, 80.0, 350.0))  # 코트 밖 (카메라 앞 사이드라인 바깥)
    assert not (-1 <= HG_court(H, *C2.foot)[1] <= 16), HG_court(H, *C2.foot)
    assert all(0 <= v < lim for v, lim in zip(rim, (W, Hh)))

    rng = np.random.default_rng(0)
    bg = cv2.resize(rng.integers(0, 256, (45, 80), dtype=np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST)
    bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, Hh))
    white, navy = (240, 240, 240), (90, 40, 20)
    for i in range(40):
        f = bg.copy()
        for p_, col in ((A2, white), (D2, navy)):  # 유니폼 가슴 색 (A2 홈 흰색, D2 어웨이 남색)
            x0, y0, x1, y1 = p_.box
            cv2.rectangle(f, (int(x0 + 0.2 * (x1 - x0)), int(y0 + 0.15 * (y1 - y0))),
                          (int(x1 - 0.2 * (x1 - x0)), int(y0 + 0.5 * (y1 - y0))), col, -1)
        s = round(i / 10 - 1.0, 3)
        if 0.1 <= s <= 0.9:
            cv2.circle(f, tuple(int(round(v)) for v in ball3d(s)), 5, (0, 128, 255), -1)
        w.write(f)
    w.release()
    shapes = []

    class Det2:
        def __init__(self, path, size=640):
            pass

        def __call__(self, img, conf=0.3, ball_conf=0.1):
            shapes.append(img.shape[:2])
            m = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (5, 120, 120), (25, 255, 255))
            n, _, st, _ = cv2.connectedComponentsWithStats(m)
            out = [DT.Det(DT.BALL, 0.2, (float(x), float(y), float(x + bw), float(y + bh)))
                   for x, y, bw, bh, area in st[1:] if area >= 15]
            return out + ([D2, A2, B2, C2] if img.shape[:2] == (Hh, W) else [])

    monkeypatch.setattr(DT, "Detector", Det2)
    cal = tmp_path / "cal"
    cal.mkdir()
    (cal / "shot_1_00.json").write_text(json.dumps({"H_court_to_image": H.tolist(),
                                                    "lens": {"k1": 0.0, "width": W, "height": Hh, "pad": 0}}))
    shots = tmp_path / "shots.csv"
    fu, fv = A2.foot
    with open(shots, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["t_sec", "u", "v", "team"])
        wr.writeheader()
        wr.writerow({"t_sec": 1.0, "u": round(fu + 3, 1), "v": round(fv, 1), "team": "home"})
        wr.writerow({"t_sec": 2.5, "u": 100, "v": 200, "team": "away"})
    out = tmp_path / "auto.csv"
    cli.main(["auto-foot", "--shots", str(shots), "--video", str(video), "--model", "x.onnx", "--no-graphics-mask",
              "--calib-dir", str(cal), "--crop", "320", "--out", str(out)])
    txt = capsys.readouterr().out
    rows = list(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert rows[0]["auto_why"] == "flight3d", txt  # 림·중력으로 3D 공 길 → 바닥 자취와 공 높이로 슈터
    assert np.hypot(float(rows[0]["u"]) - fu, float(rows[0]["v"]) - fv) < 0.2, (rows[0], D2.foot)
    assert rows[0]["auto_people"] == "3"  # 코트 밖 C2 뺌
    assert float(rows[0]["auto_3d_px"]) < 3 and 1.6 <= float(rows[0]["auto_ball_z_m"]) <= 2.8
    assert abs(float(rows[0]["auto_rim_dist_m"]) - (6.0 - FIBA.rim_from_baseline)) < 0.1
    assert abs(float(rows[0]["auto_rim_s"]) - 0.9) <= 0.06 and abs(float(rows[0]["auto_release_s"])) <= 0.1, rows[0]
    assert (320, 320) in shapes  # 림 주변을 원본 해상도로 잘라 검출
    assert rows[1]["auto_why"] == "no_calib" and rows[1]["u"] == ""

    # 팀 색: 같은 슛을 어웨이(남색) 득점이라고 하면 흰색 A2 가 빠져 D2 (팀 색이 슈터 고르기를 바꾼다)
    lab = lambda bgr: cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float).tolist()
    tc = tmp_path / "tc.json"
    tc.write_text(json.dumps({"clusters": [lab(white), lab(navy), lab((128, 128, 128))], "teams": {"home": 0, "away": 1}}))
    with open(shots, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["t_sec", "u", "v", "team"])
        wr.writeheader()
        wr.writerow({"t_sec": 1.0, "u": round(fu + 3, 1), "v": round(fv, 1), "team": "home"})
        wr.writerow({"t_sec": 1.0, "u": round(fu + 3, 1), "v": round(fv, 1), "team": "away"})
    cli.main(["auto-foot", "--shots", str(shots), "--video", str(video), "--model", "x.onnx", "--no-graphics-mask",
              "--calib-dir", str(cal), "--crop", "320", "--team-colors", str(tc), "--out", str(out)])
    txt = capsys.readouterr().out
    rows = list(csv.DictReader(open(out, encoding="utf-8-sig")))
    # 기본은 상대 팀 색이 분명한 사람만 뺌: 홈 득점이면 D2(남색) 빠지고 A2·B2(색 애매) 남음
    assert rows[0]["auto_team_people"] == "2" and (float(rows[0]["u"]), float(rows[0]["v"])) == tuple(round(v, 1) for v in A2.foot), txt
    assert rows[1]["auto_team_people"] == "2" and (float(rows[1]["u"]), float(rows[1]["v"])) == tuple(round(v, 1) for v in D2.foot), txt
    # 기본(상대 색만 뺌): B2 처럼 색이 애매한(이름 없는 회색 묶음) 사람은 남는다. --team-strict 는 득점 팀 색만.
    assert rows[1]["auto_team_match"] == "same"
    cli.main(["auto-foot", "--shots", str(shots), "--video", str(video), "--model", "x.onnx", "--no-graphics-mask",
              "--calib-dir", str(cal), "--crop", "320", "--team-colors", str(tc), "--team-strict", "--out", str(out)])
    capsys.readouterr()
    strict = list(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert strict[0]["auto_team_people"] == "1" and strict[1]["auto_team_people"] == "1"


def HG_court(H, u, v):
    from gtt import homography as HG

    return HG.image_to_court(H, u, v)


def test_team_colour_repicks_scoring_team_candidate():
    """유니폼 가슴 색 두 묶음, 팀마다 3D 로 고른 슈터의 묶음 다수결로 팀 색을 정하고, 득점 팀 후보 중 가장 좋은 사람으로 바꾼다."""
    white, navy = (230.0, 128.0, 128.0), (40.0, 135.0, 110.0)
    mk = lambda: DT.Det(DT.PERSON, 0.9, (0, 0, 10, 10))
    entries = []
    for k in range(8):
        team = "home" if k % 2 == 0 else "away"
        mine, other = (white, navy) if team == "home" else (navy, white)
        p_me, p_ot = mk(), mk()
        # 처음 고른 사람(점수 1등)이 상대 팀인 슛이 하나씩
        wrong = k in (0, 1)
        c_me = {"det": p_me, "t": -0.1, "z": 2.2, "perp": 0.2, "dist": 6.0, "score": 0.5 if wrong else 0.1, "lab": mine}
        c_ot = {"det": p_ot, "t": 0.1, "z": 2.9, "perp": 0.3, "dist": 5.0, "score": 0.2 if wrong else 0.9, "lab": other}
        cands = sorted([c_me, c_ot], key=lambda c: c["score"])
        res = {"shooter": cands[0]["det"], "why": "flight3d", "tau": cands[0]["t"], "info": {}, "cands": cands,
               "labs": [mine, other, mine, other]}
        entries.append({"team": team, "res": res, "me": p_me})
    msg = cli._team_pick(entries)
    assert "바꾼 슛 2개" in msg, msg
    assert all(e["res"]["shooter"] is e["me"] for e in entries)
    assert entries[0]["res"]["why"] == "flight3d_team" and entries[2]["res"]["why"] == "flight3d"


def test_motion_balls_finds_moving_orange_blob_only():
    """모델 없이: 이웃 화면과 달라진(움직인) 주황 덩어리만 공. 가만히 있는 주황 로고, 움직이는 회색 물체, 너무 큰 주황(유니폼)은 뺀다."""
    prev = np.full((200, 300, 3), 90, np.uint8)
    cv2.circle(prev, (250, 150), 5, (0, 128, 255), -1)  # 로고 (안 움직임)
    cv2.circle(prev, (60, 60), 5, (0, 128, 255), -1)  # 공 이전 자리
    cur = prev.copy()
    cur[:] = 90
    cv2.circle(cur, (250, 150), 5, (0, 128, 255), -1)
    cv2.circle(cur, (90, 50), 5, (0, 128, 255), -1)  # 공 지금 자리
    cv2.circle(cur, (150, 120), 5, (200, 200, 200), -1)  # 움직인 회색
    cv2.rectangle(cur, (180, 20), (230, 90), (0, 100, 230), -1)  # 큰 주황 (유니폼)
    got = DT.motion_balls(cur, cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY), r_range=(2.0, 10.0))
    assert len(got) == 1 and np.allclose(got[0].center, (90, 50), atol=1.0), [g.center for g in got]
    got = DT.motion_balls(cur, cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY), rect=(150, 0, 150, 200), r_range=(2.0, 10.0))
    assert got == []  # 자르기 밖


def test_auto_foot_repicks_people_at_release_when_shot_time_is_late(tmp_path, capsys, monkeypatch):
    """슛 시각을 샷클록으로 짐작하면 ±1초 틀린다. 슛 시각(1.8초)이 실제로 공이 떠난 때(1.0초)보다 0.8초 늦어 그 화면에선
    슈터가 이미 움직였으면, 공 길로 짐작한 손 떠난 시각 화면의 사람들로 다시 고른다(auto_pick_s)."""
    import json

    from gtt.court import FIBA
    from test_camera import _cam

    W, Hh = 640, 360
    K, R, tvec, H = _cam(f=700.0, pos=(14.0, -9.0, 7.5), look=(5.0, 7.5, 0.0), w=W, h=Hh)

    def proj(x, y, z):
        q = K @ (R @ np.array([x, y, z]) + tvec)
        return q[:2] / q[2]

    def ball3d(s):
        T = 0.9
        x = 6.0 + (FIBA.rim_from_baseline - 6.0) * s / T
        vz = (3.05 - 2.4 + 4.9 * T * T) / T
        return proj(x, 7.5, 2.4 + vz * s - 4.9 * s * s)

    def person(x, y):
        fu, fv = proj(x, y, 0.0)
        hu, hv = proj(x, y, 1.95)
        hgt = fv - hv
        return DT.Det(DT.PERSON, 0.9, (fu - 0.18 * hgt, hv, fu + 0.18 * hgt, fv))

    A_then, A_now, B = person(6.0, 7.5), person(9.0, 9.5), person(3.0, 4.0)  # 슈터는 슛 뒤 3m 넘게 옮김
    rng = np.random.default_rng(0)
    bg = cv2.resize(rng.integers(0, 256, (45, 80), dtype=np.uint8), (W, Hh), interpolation=cv2.INTER_NEAREST)
    bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, Hh))
    for i in range(40):
        f = bg.copy()
        f[:16, :16] = 255 if i >= 14 else 0  # 1.4초부터 슈터가 옮긴 화면 (가짜 검출기가 읽는 표시)
        s = round(i / 10 - 1.0, 3)
        if 0.1 <= s <= 0.9:
            cv2.circle(f, tuple(int(round(v)) for v in ball3d(s)), 5, (0, 128, 255), -1)
        w.write(f)
    w.release()

    class Det3:
        def __init__(self, path, size=640):
            pass

        def __call__(self, img, conf=0.3, ball_conf=0.1):
            m = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (5, 120, 120), (25, 255, 255))
            m[:20, :20] = 0
            n, _, st, _ = cv2.connectedComponentsWithStats(m)
            out = [DT.Det(DT.BALL, 0.2, (float(x), float(y), float(x + bw), float(y + bh)))
                   for x, y, bw, bh, area in st[1:] if area >= 15]
            if img.shape[:2] != (Hh, W):
                return out
            moved = float(img[2:14, 2:14].mean()) > 128
            return out + [A_now if moved else A_then, B]

    monkeypatch.setattr(DT, "Detector", Det3)
    cal = tmp_path / "cal"
    cal.mkdir()
    (cal / "shot_1_80.json").write_text(json.dumps({"H_court_to_image": H.tolist(),
                                                    "lens": {"k1": 0.0, "width": W, "height": Hh, "pad": 0}}))
    shots = tmp_path / "shots.csv"
    with open(shots, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["t_sec", "u", "v", "team"])
        wr.writeheader()
        wr.writerow({"t_sec": 1.8, "u": round(A_then.foot[0], 1), "v": round(A_then.foot[1], 1), "team": "home"})
    out = tmp_path / "auto.csv"
    args = ["auto-foot", "--shots", str(shots), "--video", str(video), "--model", "x.onnx", "--no-graphics-mask",
            "--calib-dir", str(cal), "--crop", "320", "--pre-s", "1.5", "--out", str(out)]
    cli.main(args)
    txt = capsys.readouterr().out
    row = next(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert row["auto_why"] == "flight3d" and abs(float(row["auto_pick_s"]) + 0.8) <= 0.15, (row, txt)
    assert np.hypot(float(row["u"]) - A_then.foot[0], float(row["v"]) - A_then.foot[1]) < 1.0
    cli.main(args[:-2] + ["--repick-s", "0", "--out", str(out)])  # 다시 고르지 않으면 못 찾거나 다른 자리
    capsys.readouterr()
    row = next(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert row["u"] == "" or np.hypot(float(row["u"]) - A_then.foot[0], float(row["v"]) - A_then.foot[1]) > 20
