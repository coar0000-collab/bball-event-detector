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


def test_auto_foot_replaces_labelled_foot(tmp_path, capsys, monkeypatch):
    """슛 시각 화면에서 슈터 발을 찍어 u, v 를 바꾸고 원래 값은 label_u/v, 차이는 auto_err_px. 못 찾으면 옆 화면, 그래도 없으면 빈칸."""
    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    for _ in range(30):
        w.write(np.full((360, 640, 3), 90, np.uint8))
    w.release()
    shooter = DT.Det(DT.PERSON, 0.8, (100, 100, 140, 200))
    ball = DT.Det(DT.BALL, 0.3, (112, 80, 122, 90))
    calls = []

    class FakeDet:
        def __init__(self, path, size=640):
            pass

        def __call__(self, img, conf=0.3, ball_conf=0.1):
            calls.append(1)
            # 첫 슛: 슛 시각 화면엔 공이 안 보이고 옆 화면에서 보임. 둘째 슛: 끝내 공 없음
            return [shooter] if len(calls) in (1,) or len(calls) >= 3 else [shooter, ball]

    monkeypatch.setattr(DT, "Detector", FakeDet)
    shots = tmp_path / "shots.csv"
    with open(shots, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["t_sec", "u", "v", "team", "zone"])
        wr.writeheader()
        wr.writerow({"t_sec": 1.0, "u": 123, "v": 196, "team": "home", "zone": ""})
        wr.writerow({"t_sec": 2.0, "u": 300, "v": 200, "team": "away", "zone": ""})
        wr.writerow({"t_sec": 2.5, "u": "", "v": "", "team": "away", "zone": "FT"})
    out = tmp_path / "auto.csv"
    cli.main(["auto-foot", "--shots", str(shots), "--video", str(video), "--model", "x.onnx", "--no-graphics-mask",
              "--search-s", "0.2", "--skip-ft", "--out", str(out)])
    txt = capsys.readouterr().out
    rows = list(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert float(rows[0]["u"]) == 120.0 and float(rows[0]["v"]) == 200.0 and rows[0]["label_u"] == "123", txt
    assert rows[0]["auto_dt"] == "-0.1" and float(rows[0]["auto_err_px"]) == 5.0, txt
    assert rows[1]["u"] == "" and rows[1]["auto_why"] == "no_ball", txt
    assert rows[2].get("auto_why", "") == "" and rows[2]["zone"] == "FT"
    assert "찾음 1/2" in txt
