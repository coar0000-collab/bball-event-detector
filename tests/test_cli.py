"""합성 영상으로 명령줄 도구 전체 흐름을 확인한다 (창을 띄우지 않는 명령만)."""
import csv
import json

import cv2
import numpy as np
import pytest

from gtt import cli
from gtt import homography as HG
from gtt import scorebug as SB
from gtt.court import FIBA, landmarks
from gtt.video import Video

from test_homography import half_court_scene, make_scene

FPS = 10


def _draw_bug(frame, home, away):
    cv2.rectangle(frame, (440, 650), (840, 700), (40, 20, 10), -1)
    cv2.putText(frame, f"{home:d}", (480, 690), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"{away:d}", (720, 690), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    video = d / "game.avi"
    # 0~4초 10:8, 4~8초 12:8 (홈 2점), 8~12초 12:11 (원정 3점). 카메라는 천천히 오른쪽으로 팬.
    scores = [(10, 8)] * 40 + [(12, 8)] * 40 + [(12, 11)] * 40
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (1280, 720))
    Hs = []
    for i, (h, a) in enumerate(scores):
        frame, H = make_scene(shift=(-1.5 * i, 0.0))
        _draw_bug(frame, h, a)
        w.write(frame)
        Hs.append(H)
    w.release()
    cfg = SB.ScorebugConfig(rois={"home": [460, 655, 110, 42], "away": [700, 655, 110, 42]}, reference_size=(1280, 720),
                            home_name="KU", away_name="YU")
    cfg.save(d / "scorebug.json")
    # 템플릿: 0~9 가 다 나오도록 등록
    t = SB.DigitTemplates()
    for val in ["10", "23", "45", "67", "89"]:
        img = np.zeros((720, 1280, 3), np.uint8)
        _draw_bug(img, int(val), int(val))
        assert SB.learn(t, cfg.crop(img, "home"), val)
    t.save(d / "digits.npz")
    # 캘리브레이션: 첫 프레임의 랜드마크 화면 좌표 (사람이 클릭한 것처럼 약간 흔들어서)
    lm = landmarks(FIBA)
    rng = np.random.default_rng(0)
    names = ["L_baseline_bot", "L_baseline_top", "L_ft_bot", "L_ft_top", "mid_sideline_bot", "mid_sideline_top"]
    pts = {n: [float(c) for c in np.array(HG.court_to_image(Hs[0], *lm[n])) + rng.normal(0, 1.0, 2)] for n in names}
    H0, _ = HG.fit_homography(pts, FIBA)
    (d / "calib.json").write_text(json.dumps({"spec": "FIBA", "t_sec": 0.0, "image_points": pts, "H_court_to_image": H0.tolist()}))
    return d, video, Hs


def test_scorebug_read_cli(synthetic):
    d, video, _ = synthetic
    out = d / "events.csv"
    cli.main(["scorebug-read", "--video", str(video), "--config", str(d / "scorebug.json"), "--templates", str(d / "digits.npz"),
              "--step", "0.5", "--out", str(out)])
    rows = list(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert [(r["team_name"], r["delta"], r["flag"]) for r in rows] == [("KU", "2", "ok"), ("YU", "3", "ok")]
    assert abs(float(rows[0]["t_sec"]) - 4.0) <= 0.5


def test_track_and_shot_cli(synthetic, capsys):
    d, video, Hs = synthetic
    track = d / "track.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(d / "calib.json"), "--step", "0.5", "--out", str(track)])
    z = np.load(track)
    assert all(s in ("calib", "ok", "recovered") for s in z["status"])
    # 10초 시점에서 탑 3점 위치 (림에서 7.4m) 픽셀을 찍으면 3점이어야 한다
    i = 10 * FPS
    u, v = HG.court_to_image(Hs[i], 1.575 + 7.4, 7.5)
    capsys.readouterr()
    cli.main(["shot", "--track", str(track), "--t", "10", "--u", str(u), "--v", str(v), "--side", "left"])
    res = json.loads(capsys.readouterr().out)
    assert res["points"] == 3 and res["zone_kr"] == "탑"
    assert abs(res["court_x"] - (1.575 + 7.4)) < 0.3
    u, v = HG.court_to_image(Hs[i], 1.575 + 4.0, 9.0)
    cli.main(["shot", "--track", str(track), "--t", "10", "--u", str(u), "--v", str(v)])
    assert json.loads(capsys.readouterr().out)["points"] == 2


def test_track_start_differs_from_calib(synthetic):
    """캘리브레이션은 6초 화면에서 했는데 0초부터 추적: 6초의 H 를 0초 화면에 그대로 붙이면 90 px 어긋난다.
    기준 화면(6초)과 맞춰 0초 화면의 H 를 찾아야 한다 (실제 영상 --start 0, calib t=120 에서 생긴 문제)."""
    d, video, Hs = synthetic
    c = json.loads((d / "calib.json").read_text())
    i6 = 6 * FPS
    c6 = {"spec": "FIBA", "t_sec": 6.0, "H_court_to_image": Hs[i6].tolist()}
    (d / "calib6.json").write_text(json.dumps(c6))
    track = d / "track6.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(d / "calib6.json"), "--start", "0", "--end", "8",
              "--step", "0.5", "--out", str(track)])
    z = np.load(track)
    pts = np.array([[5.8, 5.05], [5.8, 9.95], [14, 7.5]])
    for t, H, s in zip(z["times"], z["H"], z["status"]):
        if not np.all(np.isfinite(H)):
            continue
        Ht = Hs[int(round(t * FPS))]
        assert np.linalg.norm(HG.project(H, pts) - HG.project(Ht, pts), axis=1).mean() < 3, (t, s)
    assert z["status"][0] == "recovered"
    assert sum(np.all(np.isfinite(H)) for H in z["H"]) >= len(z["H"]) - 1


def test_extra_calib_inserted_at_its_time(synthetic):
    """샘플 간격(0.5초)에 없는 시각(6.3초)에 맞춘 캘리브레이션도 그 시각 그대로 결과에 들어간다 (실제 영상 204.5s·309.5s)."""
    d, video, Hs = synthetic
    (d / "calib63.json").write_text(json.dumps({"spec": "FIBA", "t_sec": 6.3, "H_court_to_image": Hs[63].tolist()}))
    (d / "calib_no_t.json").write_text(json.dumps({"spec": "FIBA", "H_court_to_image": Hs[70].tolist()}))
    track = d / "track63.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(d / "calib.json"), "--calib", str(d / "calib63.json"),
              "--calib", str(d / "calib_no_t.json"), "--end", "8", "--step", "0.5", "--out", str(track)])
    z = np.load(track)
    i = int(np.argmin(np.abs(z["times"] - 6.3)))
    assert abs(z["times"][i] - 6.3) < 1e-6 and z["status"][i] == "calib"
    assert np.allclose(z["H"][i], Hs[63])
    assert list(z["times"]) == sorted(z["times"])
    assert sum(s == "calib" for s in z["status"]) == 2  # 시각 없는 파일은 빠진다


def test_court_lookup_skips_missing_sample(tmp_path):
    """가장 가까운 샘플이 좌표 없음(coast)이면 tol 안의 다음 가까운 샘플을 쓴다 (실제 영상 309.5s)."""
    nan = np.full((3, 3), np.nan)
    track = tmp_path / "t.npz"
    np.savez(track, times=np.array([309.2, 309.4, 309.6]), H=np.stack([np.eye(3) * 2, nan, np.eye(3) * 3]),
             line_score=np.array([0.9, 0.48, 0.9]), status=np.array(["ok", "coast", "ok"]))
    look = cli._CourtLookup(None, str(track))
    H, dt = look.nearest(309.45)
    assert H[0, 0] == 3 and abs(dt - 0.15) < 1e-9
    assert look.at(309.45, tol=0.1) is None


def test_overlay_cli(synthetic):
    d, video, _ = synthetic
    out = d / "ov.png"
    cli.main(["overlay", "--video", str(video), "--t", "0", "--calib", str(d / "calib.json"), "--out", str(out)])
    assert cv2.imread(str(out)) is not None


def test_demo_runs_end_to_end(tmp_path):
    from gtt.demo import run
    res = run(tmp_path / "demo", seconds=20)
    assert res["점수 변화"].startswith("정답 2개 중 2개 맞음")  # 6초 +2, 14초 +3
    assert all(s["맞음"] for s in res["슛 판정 상세"])
    assert (tmp_path / "demo" / "overlay_grid.png").exists()


def test_lens_fit_and_track_with_lens(tmp_path, capsys):
    """렌즈가 휜 영상: lens-fit 으로 k1 을 찾고, track-court --lens 로 편 화면에서 추적하고, 원본 화면에서 찍은 발 위치를
    shot 이 편 화면으로 옮겨 판정한다. 화면 왼쪽 아래 가장자리, 라인 바로 바깥(+0.06m) 슛: 휜 화면에 맞춘 H 만으로는
    (라인 보정을 못 하면) 라인까지 거리가 0.04m 넘게 틀리지만(흰 선 가장자리를 덜 잡던 예전 검출에서는 -0.02m 로 2점),
    휨을 펴면 맞는다."""
    from test_lens import distorted_scene

    from gtt import homography as HG
    from gtt.court import FIBA
    from gtt.lens import Lens

    k1 = -0.12
    video = tmp_path / "bent.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    truth = []
    for i in range(30):  # 3초, 천천히 오른쪽으로 팬
        raw, Hideal, lens, Hc = distorted_scene(k1, shift=(-3.0 * i, 0.0))
        cv2.rectangle(raw, (500, 660), (780, 712), (30, 20, 20), -1)  # 스코어버그 (움직이지 않음)
        cv2.putText(raw, "47 52", (540, 700), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)
        w.write(raw)
        truth.append((Hideal, Hc))
    w.release()
    # 사람이 원본(휜) 화면에서 맞춘 캘리브레이션 = 휨을 무시한 H 를 라인에 맞춘 것
    raw0 = Video(str(video)).frame_at(0.0)
    H = truth[0][0]
    for _ in range(4):
        H, _ = HG.refine_homography(raw0, H, FIBA)
    (tmp_path / "calib.json").write_text(json.dumps({"spec": "FIBA", "t_sec": 0.0, "H_court_to_image": H.tolist()}))
    lens_json = tmp_path / "lens.json"
    cli.main(["lens-fit", "--video", str(video), "--calib", str(tmp_path / "calib.json"), "--out", str(lens_json)])
    got = Lens.load(lens_json)
    assert abs(got.k1 - k1) <= 0.021, got
    track = tmp_path / "t.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(tmp_path / "calib.json"), "--lens", str(lens_json),
              "--step", "0.5", "--out", str(track)])
    z = np.load(track)
    look = cli._CourtLookup(None, str(track))
    assert look.lens is not None and abs(look.lens.k1 - got.k1) < 1e-9
    good = [i for i, H in enumerate(z["H"]) if np.all(np.isfinite(H))]
    assert len(good) >= 5
    # 편 화면 정답 H 와 비교 (정답은 k1 로 편 화면, 찾은 k1 과 조금 다를 수 있어 원본 화면 점으로 비교)
    for i in good:
        t = float(z["times"][i])
        Hideal = truth[int(round(t * 10))][0]
        for x, y in [(1.575 + 6.0, 7.5), (3.0, 2.0), (8.0, 13.0)]:
            u_true, v_true = Lens(k1, 1280, 720).distort_pts([HG.court_to_image(Hideal, x, y) + np.array([Lens(k1, 1280, 720).pad] * 2)])[0]
            uc, vc = HG.court_to_image(z["H"][i], x, y)
            ur, vr = look.to_raw(uc, vc)
            assert np.hypot(ur - u_true, vr - v_true) < 3.0, (t, x, y)
    # 화면 아래쪽 45도 3점 라인 바로 바깥(림 쪽 발끝 +0.12m)에서 쏜 슛: 원본 화면에서 찍은 두 발 가운데
    lens_true = Lens(k1, 1280, 720)
    th = np.radians(75)
    d = FIBA.three_radius + 0.06 + FIBA.foot_reach
    x, y = 1.575 + d * np.cos(th), 7.5 + d * np.sin(th)
    u, v = lens_true.distort_pts([np.array(HG.court_to_image(truth[0][0], x, y)) + lens_true.pad])[0]
    raw_call = HG.classify_click(H, u, v, FIBA, side="left")  # 휨 무시
    capsys.readouterr()
    cli.main(["shot", "--track", str(track), "--t", "0", "--u", str(u), "--v", str(v), "--side", "left"])
    out = json.loads(capsys.readouterr().out)
    assert out["points"] == 3 and abs(out["margin_m"] - 0.06) < 0.04
    assert abs(raw_call.margin - 0.06) > 2 * abs(out["margin_m"] - 0.06)  # 휨을 무시하면 라인까지 거리가 더 틀린다
    cli.main(["shot", "--track", str(track), "--t", "0", "--u", str(u), "--v", str(v), "--video", str(video), "--side", "left"])
    out = json.loads(capsys.readouterr().out)
    assert out["points"] == 3 and abs(out["margin_m"] - 0.06) < 0.04


def _punch_holes(src, dst, lo, hi):
    """추적 결과에서 lo~hi 초 샘플을 '좌표 없음(coast)'으로 바꾼 사본 (실제 중계: 스코어버그 바로 위 슛 장면에서 3~4초씩 놓침)."""
    z = dict(np.load(src))
    gap = (z["times"] > lo) & (z["times"] < hi)
    H = z["H"].copy()
    H[gap] = np.nan
    st = z["status"].astype("<U10")
    st[gap] = "coast"
    z["H"], z["status"] = H, st
    np.savez(dst, **z)


def test_shot_bridges_missing_frames_from_both_sides(synthetic, capsys, tmp_path):
    """슛 프레임 앞뒤 3초가 좌표 없음이어도, 앞(4초)·뒤(8초) 정상 화면에서 각각 화면 이동으로 따라온 두 H 가 발 자리에서
    만나면 그것으로 판정한다. 영상이 없으면(이동을 못 따라가면) 예전처럼 좌표 없음."""
    d, video, Hs = synthetic
    track = tmp_path / "tr.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(d / "calib.json"), "--step", "0.5", "--out", str(track)])
    holes = tmp_path / "holes.npz"
    _punch_holes(track, holes, 4.4, 7.6)
    i = 60  # 6.0초
    capsys.readouterr()
    for x, y, pts in ((1.575 + 7.4, 7.5, 3), (1.575 + 4.0, 9.0, 2)):
        u, v = HG.court_to_image(Hs[i], x, y)
        cli.main(["shot", "--track", str(holes), "--video", str(video), "--t", "6.0", "--u", str(u), "--v", str(v),
                  "--side", "left"])
        res = json.loads(capsys.readouterr().out)
        assert res["h_source"] == "two-way" and res["points"] == pts, res
        assert np.hypot(res["court_x"] - x, res["court_y"] - y) < 0.15
        assert res["h_agree_m"] < 0.1
    with pytest.raises(SystemExit):
        cli.main(["shot", "--track", str(holes), "--t", "6.0", "--u", str(u), "--v", str(v)])
    # 샘플 사이 프레임(6.3초)도 가까운 샘플 H 를 그대로 쓰지 않고 화면 이동만큼 옮겨서 쓴다
    u, v = HG.court_to_image(Hs[63], 1.575 + 7.4, 7.5)
    cli.main(["shot", "--track", str(track), "--video", str(video), "--t", "6.3", "--u", str(u), "--v", str(v), "--side", "left"])
    res = json.loads(capsys.readouterr().out)
    assert res["h_source"] in ("two-way", "near") and abs(res["court_x"] - (1.575 + 7.4)) < 0.1


def test_shot_inside_cut_has_no_court(tmp_path, capsys):
    """슛 시각이 화면 전환(리플레이·광고) 안이면 앞뒤에서 이어 올 수 없다 → 지어내지 않고 좌표 없음."""
    video = tmp_path / "cut.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (1280, 720))
    rng = np.random.default_rng(3)
    Hs = []
    for i in range(80):
        frame, H = make_scene(shift=(-1.5 * i, 0.0))
        if 40 <= i < 50:  # 4~5초: 전혀 다른 화면
            frame = cv2.GaussianBlur(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8), (7, 7), 0)
        w.write(frame)
        Hs.append(H)
    w.release()
    (tmp_path / "calib.json").write_text(json.dumps({"spec": "FIBA", "t_sec": 0.0, "H_court_to_image": Hs[0].tolist()}))
    track = tmp_path / "t.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(tmp_path / "calib.json"), "--step", "0.5", "--out", str(track)])
    u, v = HG.court_to_image(Hs[45], 1.575 + 7.4, 7.5)
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        cli.main(["shot", "--track", str(track), "--video", str(video), "--t", "4.5", "--u", str(u), "--v", str(v)])
    assert "none" in str(e.value)


def test_rejudge_cli(synthetic, tmp_path, capsys):
    """click-shots CSV 를 다시 판정: 자유투·사람 라인 판정은 지키고, 좌표 없던 슛도 이어 와서 판정한다."""
    d, video, Hs = synthetic
    track = tmp_path / "tr.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(d / "calib.json"), "--step", "0.5", "--out", str(track)])
    holes = tmp_path / "holes.npz"
    _punch_holes(track, holes, 4.4, 7.6)
    rows = []
    for t, x, y, zone, line_call in ((3.0, 1.575 + 7.4, 7.5, "", ""), (6.0, 1.575 + 4.0, 9.0, "", ""),
                                     (6.5, 5.8 + 0.3, 7.5, "FT", ""), (10.0, 1.575 + 7.4, 7.5, "", "on")):
        u, v = HG.court_to_image(Hs[int(round(t * FPS))], x, y)
        rows.append({"t_sec": t, "team": "home", "result": "MADE", "u": round(u, 1), "v": round(v, 1), "zone": zone,
                     "points": "", "line_call": line_call, "court_x": "99", "h_source": "old"})  # 예전 판정 값
    src = tmp_path / "shots.csv"
    cli._write_csv(str(src), rows)
    out = tmp_path / "re.csv"
    cli.main(["rejudge", "--shots", str(src), "--track", str(holes), "--video", str(video), "--side", "left", "--out", str(out)])
    got = list(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert [g["points"] for g in got] == ["3", "2", "1", "2"]
    assert [g["court_points"] for g in got] == ["3", "2", "2", "3"]  # 사람 판정·자유투 전 코트만의 점수
    assert got[1]["h_source"] == "two-way" and got[0]["h_source"] in ("two-way", "track")
    assert all(g["court_x"] != "99" for g in got)  # 예전 좌표가 남지 않는다
    tr = np.load(track)
    assert tr["H_pred"].shape == tr["H"].shape  # 진단용 예측 위치도 샘플마다 저장


def test_graphics_box_with_calib_flags_hidden_line(tmp_path, capsys):
    """캘리브레이션(--calib)으로 판정할 때도 --graphics-box 로 준 스코어버그 자리는 라인으로 쓰지 않는다.
    실제 B-LAB 447s: 추적 결과가 아니라 캘리브레이션으로 판정하니 그래픽 자리가 비어, 가려진 3점 라인 대신 스코어버그 윗변을
    라인으로 잡아(+1.9px) 2점으로 확정했다. 이제 라인이 가려진 것으로 보고 사람 판정(near_line)으로 넘긴다."""
    from test_homography import _bug

    from gtt.court import FIBA as F

    frame, Htrue = make_scene()
    x, y = 1.575 + F.three_radius * np.cos(np.radians(60)), 7.5 + F.three_radius * np.sin(np.radians(60))
    u, v = HG.court_to_image(Htrue, x, y)
    x0, y0 = int(u) - 170, int(v) - 160
    fb = _bug(frame.copy(), x0=x0, y0=y0, w=340, h=320)
    cv2.line(fb, (x0, y0), (x0 + 340, y0), (255, 255, 255), 2)  # 그래픽 윗변의 흰 테두리
    video = tmp_path / "still.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (1280, 720))
    for _ in range(20):
        w.write(fb)
    w.release()
    calib = tmp_path / "c.json"
    calib.write_text(json.dumps({"spec": "FIBA", "t_sec": 0.0, "H_court_to_image": Htrue.tolist()}))
    xi, yi = 1.575 + (F.three_radius - 0.4) * np.cos(np.radians(60)), 7.5 + (F.three_radius - 0.4) * np.sin(np.radians(60))
    uf, vf = HG.court_to_image(Htrue, xi, yi)
    box = tmp_path / "graphics.json"
    box.write_text(json.dumps({"boxes": [[(x0 - 6) / 2, (y0 - 6) / 2, 352 / 2, 332 / 2]], "reference_size": [640, 360]}))
    capsys.readouterr()
    cli.main(["shot", "--calib", str(calib), "--video", str(video), "--t", "1.0", "--u", str(uf), "--v", str(vf),
              "--side", "left", "--graphics-box", str(box)])
    res = json.loads(capsys.readouterr().out)
    assert res["line_hidden"] and res["near_line"] and res["line_snap_px"] == ""
    m = cli._graphics_boxes([str(box), "0,0,10,10"], (720, 1280))
    assert m[y0, x0] and m[5, 5] and not m[y0 - 20, x0 - 20]


def test_shot_multi_view_when_no_good_sample_nearby(synthetic, capsys, tmp_path):
    """앞뒤 정상 샘플이 이어 오기 창(--window) 밖에 있으면(실제 B-LAB: 20~80초씩 정상 샘플 없음), 앞뒤 2분 안의 정상 화면들과
    직접 맞춰 서로 다른 시각의 화면 여러 장이 같은 답을 낼 때만 쓴다."""
    d, video, Hs = synthetic
    track = tmp_path / "tr.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(d / "calib.json"), "--step", "0.5", "--out", str(track)])
    holes = tmp_path / "holes.npz"
    _punch_holes(track, holes, 3.9, 9.1)
    i = 65
    u, v = HG.court_to_image(Hs[i], 1.575 + 7.4, 7.5)
    capsys.readouterr()
    cli.main(["shot", "--track", str(holes), "--video", str(video), "--t", "6.5", "--u", str(u), "--v", str(v),
              "--side", "left", "--window", "2"])
    res = json.loads(capsys.readouterr().out)
    assert res["h_source"] == "multi-view" and res["h_votes"] >= 2, res
    assert res["points"] == 3 and abs(res["court_x"] - (1.575 + 7.4)) < 0.15


def test_track_around_shots_only(synthetic, tmp_path):
    """--around: 경기 전체 대신 슛 앞뒤 창만 추적해 npz 하나로 합친다 (실제 KBA 92분 전체 추적이 하루 가까이 걸림)."""
    d, video, Hs = synthetic
    shots = tmp_path / "s.csv"
    cli._write_csv(str(shots), [{"t_sec": 3.0, "u": 1, "v": 1}, {"t_sec": 9.5, "u": 1, "v": 1}, {"t_sec": 3.5, "u": "", "v": ""}])
    assert cli._around_windows(str(shots), 1.5, 1.0) == [(1.5, 4.5), (8.0, 10.5)]  # 겹친 창은 합침
    out = tmp_path / "around.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(d / "calib.json"), "--step", "0.5",
              "--around", str(shots), "--before", "1.5", "--after", "1.0", "--out", str(out)])
    z = np.load(out)
    t = z["times"]
    assert np.all(((t >= 1.5) & (t <= 4.5)) | ((t >= 8.0) & (t <= 10.5)) | (t == 0.0))
    assert np.all(np.diff(t) > 0) and z["H_pred"].shape == z["H"].shape
    st = z["status"].astype(str)
    good = np.isin(st, cli._GOOD) & (t >= 8.0)
    assert good.sum() >= 3
    i = int(np.flatnonzero(good)[0])
    Htrue = Hs[int(round(t[i] * FPS))]
    assert HG.h_distance(z["H"][i], Htrue, (720, 1280)) < 4.0


def test_gym_spec_json(tmp_path):
    """체육관별 규격 JSON: 칠한 3점 라인이 FIBA 와 다른 체육관(옛 6.25m, 두 줄 등)은 그 라인으로 판정한다."""
    from gtt import court as C

    p = tmp_path / "gym.json"
    p.write_text(json.dumps({"base": "FIBA", "three_radius": 7.0}), encoding="utf-8")
    sp = cli._spec(str(p))
    assert sp.name == "gym" and sp.three_radius == 7.0 and sp.key_width == C.FIBA.key_width
    x, y = sp.rim_from_baseline + 6.9, sp.width / 2  # 탑, 림에서 6.9m
    assert C.classify_shot(x, y, C.FIBA, side="left").points == 3
    assert C.classify_shot(x, y, sp, side="left").points == 2
    assert cli._spec("fiba") is C.FIBA
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"three_radiu": 7.0}), encoding="utf-8")
    with pytest.raises(SystemExit):
        cli._spec(str(bad))


def test_calib_edit_saves(synthetic, tmp_path, monkeypatch):
    """calib-edit: 창에서 S 를 누른 것처럼 저장하면 H·원본 화면 좌표 image_points 가 들어가고, 덮어쓸 때 처음 한 번 백업한다."""
    from gtt import calib_edit as CE

    d, video, Hs = synthetic
    calib = tmp_path / "c.json"
    calib.write_text((d / "calib.json").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(CE, "run", lambda frame, H, spec, save, *a, **k: save(H) or True)
    cli.main(["calib-edit", "--video", str(video), "--calib", str(calib)])
    o = json.loads(calib.read_text(encoding="utf-8"))
    assert o["edited_with"] == "calib-edit" and len(o["image_points"]) >= 4 and "lens" not in o
    assert (tmp_path / "c.bak.json").exists()
    H2, _ = HG.fit_homography({k: tuple(v) for k, v in o["image_points"].items()}, FIBA)
    assert HG.h_distance(H2, np.array(o["H_court_to_image"]), (720, 1280)) < 0.5


def test_shot_skips_h_the_camera_cannot_make(synthetic, capsys, tmp_path):
    """슛 프레임의 추적 H 가 코트를 5m 옮긴 틀린 H(consensus)면, 캘리브레이션 카메라 자리에서는 나올 수 없는 화면이라 버리고
    앞뒤 정상 화면에서 이어 온다 (버린 이유는 h_reject). 맞는 추적 샘플은 모두 카메라 자리와 몇 px 안."""
    d, video, Hs = synthetic
    track = tmp_path / "tr.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(d / "calib.json"), "--step", "0.5", "--out", str(track)])
    z = dict(np.load(track))
    assert len(z["cam_C"]) == 1 and tuple(z["frame_shape"]) == (720, 1280)
    assert np.nanmax(z["cam_px"]) < 8
    i = int(np.argmin(np.abs(z["times"] - 6.0)))
    H = z["H"].copy()
    H[i] = H[i] @ np.array([[1, 0, 5.0], [0, 1, 0], [0, 0, 1]])
    st = z["status"].astype("<U10")
    st[i] = "consensus"
    z["H"], z["status"] = H, st
    bad = tmp_path / "bad.npz"
    np.savez(bad, **z)
    x, y = 1.575 + 7.4, 7.5
    u, v = HG.court_to_image(Hs[60], x, y)
    capsys.readouterr()
    cli.main(["shot", "--track", str(bad), "--video", str(video), "--t", "6.0", "--u", str(u), "--v", str(v), "--side", "left",
              "--max-cam-px", "8"])
    res = json.loads(capsys.readouterr().out)
    assert res["h_source"] != "track" and res["points"] == 3 and res["h_reject"].startswith("track:카메라"), res
    assert np.hypot(res["court_x"] - x, res["court_y"] - y) < 0.15 and res["h_cam_px"] < 8
    # 진단: 카메라 자리 검사 전에 만든 npz 처럼 cam_px 가 없어도 다시 재서 틀린 샘플 구간을 보여 준다
    z.pop("cam_px"), z.pop("cam_C"), z.pop("frame_shape")
    np.savez(bad, **z)
    cli.main(["cam-check", "--track", str(bad), "--video", str(video), "--out", str(tmp_path / "cam.csv")])
    out = capsys.readouterr()
    assert "넘는 구간 1개" in out.out and "consensus" in out.out and "카메라 자리 (캘리브레이션 1)" in out.err


def test_shot_skips_h_that_puts_foot_in_other_half(synthetic, capsys, tmp_path):
    """공격 방향(--side)을 알 때, 슛 프레임 H 가 발을 하프라인 너머(반대쪽 골대 근처)로 옮기면 그 H 는 버리고 앞뒤에서 이어 온다.
    (실제 B-LAB holdout 383·414·447·529s: 틀린 H 로 '탑 3점, 라인까지 11~18m' — 발이 반대쪽 림 근처였다)
    공격 방향을 모르면 가까운 림으로 판정하므로 이 검사는 하지 않는다."""
    d, video, Hs = synthetic
    track = tmp_path / "tr.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(d / "calib.json"), "--step", "0.5", "--out", str(track)])
    z = dict(np.load(track))
    i = int(np.argmin(np.abs(z["times"] - 6.0)))
    H = z["H"].copy()
    H[i] = H[i] @ np.array([[1, 0, -14.0], [0, 1, 0], [0, 0, 1]])  # 발이 14m 오른쪽(반대쪽 골대 3m 앞)으로 옮겨지는 틀린 H
    z["H"] = H
    bad = tmp_path / "bad.npz"
    np.savez(bad, **z)
    x, y = 1.575 + 7.4, 7.5
    u, v = HG.court_to_image(Hs[60], x, y)
    capsys.readouterr()
    cli.main(["shot", "--track", str(bad), "--video", str(video), "--t", "6.0", "--u", str(u), "--v", str(v), "--side", "left"])
    res = json.loads(capsys.readouterr().out)
    assert res["h_source"] != "track" and res["points"] == 3 and res["h_reject"].startswith("track:반대쪽코트"), res
    assert np.hypot(res["court_x"] - x, res["court_y"] - y) < 0.15
    cli.main(["shot", "--track", str(bad), "--video", str(video), "--t", "6.0", "--u", str(u), "--v", str(v)])
    res = json.loads(capsys.readouterr().out)
    assert res["h_source"] == "track" and res["side"] == "right" and res["points"] == 2  # 방향을 모르면 못 거름
    # 진단: 그 샘플만 흰 선과 어긋난다. 사이드라인·하프라인↔베이스라인은 옮겨도 겹쳐 줄 60% 가 '맞음' 이지만, 키·아크처럼
    # 자리가 하나뿐인 줄은 1/3 만 맞는다 → consensus 였다면 버림 (화면 가운데가 보는 코트 x 도 14m 옮겨짐)
    out_csv = tmp_path / "lines.csv"
    cli.main(["line-check", "--track", str(bad), "--video", str(video), "--status", "", "--start", "5.4", "--end", "6.6",
              "--out", str(out_csv)])
    with open(out_csv, encoding="utf-8-sig") as f:
        rows = {round(float(r["t_sec"]), 1): r for r in csv.DictReader(f)}
    assert rows[6.0]["contradict"] == "1" and float(rows[6.0]["distinct_frac"]) < 0.5
    assert rows[5.5]["contradict"] == rows[6.5]["contradict"] == "0" and float(rows[5.5]["distinct_frac"]) > 0.9
    assert float(rows[6.0]["center_x"]) - float(rows[5.5]["center_x"]) > 10


def test_shot_drops_far_court_h_even_if_lines_fit(synthetic, capsys, tmp_path):
    """코트는 180° 돌려도 흰 선이 똑같아서 키·아크까지 흰 선과 다 맞는 H 라도, 공격 방향(--side)으로 보아 발이 반대쪽 코트로
    가면 버리고 앞뒤에서 이어 온다. 돌려 쓰지 않는다.
    (실제 B-LAB holdout 383·414·447·529s: 그런 H 는 쌍둥이가 아니라 팬·줌이 틀린 H 였다 — 돌리면 529s 레이업이 6m)"""
    d, video, Hs = synthetic
    track = tmp_path / "tr.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(d / "calib.json"), "--step", "0.5", "--out", str(track)])
    z = dict(np.load(track))
    i = int(np.argmin(np.abs(z["times"] - 6.0)))
    H = z["H"].copy()
    H[i] = H[i] @ np.array([[-1.0, 0, 28.0], [0, -1.0, 15.0], [0, 0, 1]])  # 흰 선은 다 맞는 180° 쌍둥이
    z["H"] = H
    bad = tmp_path / "twin.npz"
    np.savez(bad, **z)
    capsys.readouterr()
    for x, y, pts in ((1.575 + 7.4, 7.5, 3), (1.575 + 4.0, 9.0, 2)):
        u, v = HG.court_to_image(Hs[60], x, y)
        cli.main(["shot", "--track", str(bad), "--video", str(video), "--t", "6.0", "--u", str(u), "--v", str(v),
                  "--side", "left"])
        res = json.loads(capsys.readouterr().out)
        assert res["h_source"] not in ("track", "none") and "+" not in res["h_source"], res
        assert res["points"] == pts and res["h_reject"].startswith("track:반대쪽코트"), res
        assert np.hypot(res["court_x"] - x, res["court_y"] - y) < 0.15


def test_shot_one_way_when_shot_frame_is_blurry(synthetic, capsys, tmp_path, monkeypatch):
    """슛 뒤로는 좌표가 없고(놓침) 슛 순간 화면은 흐려 라인 정합이 안 되며 다른 화면들과도 못 맞출 때, 1초 전 정상 샘플에서 화면
    이동으로 따라온 H 로 그린 키·아크가 슛 화면 흰 선과 맞으면 쓴다 ("one-way"). 이어 온 시간만큼 라인 근처 기준이 넓어진다.
    (실제 KBA D201 181·529.6·1038.5s: 1~2초 전까지 정상, 슛 직전 팬·줌에서 놓침)"""
    d, video, Hs = synthetic
    track = tmp_path / "tr.npz"
    cli.main(["track-court", "--video", str(video), "--calib", str(d / "calib.json"), "--step", "0.5", "--out", str(track)])
    holes = tmp_path / "holes.npz"
    _punch_holes(track, holes, 5.2, 30.0)
    real_refine = HG.refine_homography
    monkeypatch.setattr(HG, "refine_homography",
                        lambda frame, H, *a, **k: (H, 0.3, (6, 1, 0)) if k.get("return_support") else (H, 0.3))
    monkeypatch.setattr(cli, "_multi_view", lambda *a, **k: (None, a[9]))
    x, y = 1.575 + 7.4, 7.5
    u, v = HG.court_to_image(Hs[62], x, y)
    capsys.readouterr()
    cli.main(["shot", "--track", str(holes), "--video", str(video), "--t", "6.2", "--u", str(u), "--v", str(v), "--side", "left"])
    res = json.loads(capsys.readouterr().out)
    assert res["h_source"] == "one-way" and res["points"] == 3 and abs(res["h_gap_s"] - 1.2) < 0.01, res
    assert np.hypot(res["court_x"] - x, res["court_y"] - y) < 0.15
    assert res["margin_sigma_m"] >= 0.15 * 1.2 - 1e-6
    # 3초(--one-way-s) 넘게 떨어지면 쓰지 않는다 (여기선 4.7초)
    _punch_holes(track, holes, 1.9, 30.0)
    with pytest.raises(SystemExit) as e:
        cli.main(["shot", "--track", str(holes), "--video", str(video), "--t", "6.2", "--u", str(u), "--v", str(v),
                  "--side", "left"])
    assert "none" in str(e.value)
    monkeypatch.setattr(HG, "refine_homography", real_refine)


def test_hidden_lines_learns_court_spots_the_camera_never_sees(tmp_path, capsys):
    """캘리브레이션 화면에서 화면 안인데도 늘 흰 선이 안 보이는 자리(예: 화면 아래 끝 가까운 사이드라인)를 찾아 규격 JSON 의
    hidden 으로 저장하고, 그 규격으로는 맞는 H 의 일치율·줄 검사가 제대로 나온다.
    (실제 KBA D201: 가까운 사이드라인·코너 직선·하프라인 아래쪽이 늘 0~15% → 맞는 H 도 0.57~0.67, 줄 10개 중 5~6개)"""
    from test_homography import half_court_scene, make_scene

    frame, H = make_scene(shift=(-200.0, 0.0))
    # 코트 y=0 사이드라인을 따라 띠를 칠해 가린다 (관중·기록석에 늘 가리는 자리)
    band = np.array([HG.court_to_image(H, x, y) for x, y in [(-2, -0.8), (30, -0.8), (30, 0.8), (-2, 0.8)]], np.float32)
    cv2.fillPoly(frame, [np.round(band).astype(np.int32)], (60, 60, 60))
    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    for _ in range(10):
        w.write(frame)
    w.release()
    calib = tmp_path / "calib.json"
    calib.write_text(json.dumps({"spec": "FIBA", "t_sec": 0.0, "H_court_to_image": H.tolist()}))
    out = tmp_path / "court_hidden.json"
    cli.main(["hidden-lines", "--video", str(video), "--calib", str(calib), "--no-graphics-mask", "--out", str(out),
              "--image", str(tmp_path / "hidden.png")])
    txt = capsys.readouterr().out
    assert "boundary" in txt and (tmp_path / "hidden.png").exists()
    spec = cli._spec(str(out))
    assert len(spec.hidden) >= 5
    # 가린 사이드라인(y=0)은 빠지고, 키·아크·반대쪽 사이드라인은 그대로
    assert not HG.unhidden(spec, np.array([[10.0, 0.0], [20.0, 0.0]])).any()
    assert HG.unhidden(spec, np.array([[5.8, 7.5], [1.575 + 6.75, 7.5], [10.0, 15.0]])).all()
    raw = Video(str(video)).frame_at(0.0)
    _, s0, sup0 = HG.refine_homography(raw, H, FIBA, return_support=True)
    _, s1, sup1 = HG.refine_homography(raw, H, spec, return_support=True)
    assert s1 > s0 and s1 >= 0.9
    assert sup1[0] < sup0[0] or sup1[1] / sup1[0] >= sup0[1] / sup0[0]
    # 화면이 한 장뿐이면 --min-views 2 로는 아무것도 안 넣는다 (한 장에서만 가린 것은 선수일 수 있음)
    out2 = tmp_path / "court_hidden2.json"
    cli.main(["hidden-lines", "--video", str(video), "--calib", str(calib), "--no-graphics-mask", "--min-views", "2",
              "--out", str(out2)])
    assert cli._spec(str(out2)).hidden == ()
    cli.main(["hidden-lines", "--video", str(video), "--calib", str(calib), "--calib", str(calib), "--no-graphics-mask",
              "--min-views", "2", "--out", str(out2)])
    assert cli._spec(str(out2)).hidden == spec.hidden


def test_frame_fit_finds_per_frame_lens_for_zoomed_view(tmp_path, capsys):
    """줌 렌즈는 줌에 따라 휨이 달라, 기준 화면의 k1 하나로 편 화면끼리는 화면 변환 하나로 맞지 않는다. frame-fit 은 대상
    화면의 k1 을 바꿔 가며 기준 화면에서 옮겨 와 흰 선에 맞추고, 가장 잘 맞는 k1 과 H 를 그 화면의 캘리브레이션으로 낸다.
    (실제 KBA D201: k1 -0.26 하나로는 줌이 다른 24 화면이 특징점 500~850개인데도 일치율 0.06~0.69 로 틀렸다)"""
    from test_lens import distorted_scene

    from gtt.lens import Lens

    raw_a, _, lens_a, Ha = distorted_scene(-0.10, shift=(0.0, 0.0))
    raw_b, _, lens_b, Hb = distorted_scene(-0.22, shift=(-90.0, 15.0))
    video = tmp_path / "zoom.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    for i in range(20):
        w.write(raw_a if i < 10 else raw_b)
    w.release()
    calib = tmp_path / "anchor.json"
    calib.write_text(json.dumps({"spec": "FIBA", "t_sec": 0.0, "H_court_to_image": Ha.tolist(), "lens": lens_a.as_dict()}))
    out = tmp_path / "ff"
    cli.main(["frame-fit", "--video", str(video), "--calib", str(calib), "--t", "1.5", "--no-graphics-mask",
              "--k-min", "-0.30", "--k-max", "-0.04", "--k-step", "0.06", "--out-dir", str(out)])
    txt = capsys.readouterr().out
    d = json.loads((out / "frame_1_50.json").read_text())
    assert abs(d["lens"]["k1"] - (-0.22)) < 0.035 and d["line_score"] >= 0.9, txt
    lb = Lens(**d["lens"])
    H = np.array(d["H_court_to_image"])
    for x, y in [(1.575 + 6.0, 7.5), (3.0, 2.0), (8.0, 13.0), (14.0, 7.5)]:
        p = lb.distort_pts([HG.court_to_image(H, x, y)])[0]
        q = lens_b.distort_pts([HG.court_to_image(Hb, x, y)])[0]
        assert np.hypot(*(p - q)) < 4.0, (x, y)
    # 그 화면 캘리브레이션으로 바로 판정: 원본 화면에서 찍은 발(3점 라인 0.3m 바깥)을 그 화면의 렌즈로 펴서 본다
    th = np.radians(40)
    dd = FIBA.three_radius + 0.3 + FIBA.foot_reach
    x, y = 1.575 + dd * np.cos(th), 7.5 + dd * np.sin(th)
    u, v = lens_b.distort_pts([HG.court_to_image(Hb, x, y)])[0]
    cli.main(["shot", "--calib", str(out / "frame_1_50.json"), "--u", str(u), "--v", str(v), "--side", "left"])
    res = json.loads(capsys.readouterr().out)
    assert res["points"] == 3 and abs(res["margin_m"] - 0.3) < 0.08, res
    # 다른 렌즈의 편 화면에서 맞춘 캘리브레이션은 추적 렌즈의 편 화면으로 옮겨 쓴다. 두 편 화면 사이는 화면 변환 하나가
    # 아니라 근사라서 화면 가장자리는 10px 안팎 어긋난다 (추적 앵커의 출발점으로는 충분)
    Hc, _ = cli._calib_on_canvas(H, d, raw_b, lens_a, FIBA, None)
    for x, y in [(5.8, 7.5), (14.0, 7.5), (8.0, 13.0)]:
        p = lens_a.distort_pts([HG.court_to_image(Hc, x, y)])[0]
        q = lens_b.distort_pts([HG.court_to_image(Hb, x, y)])[0]
        assert np.hypot(*(p - q)) < 20.0, (x, y)


def _ff_video(tmp_path, pan_before=False, pan_after=False):
    """기준 화면 A(k1 -0.10, t=0), 대상 화면 B(k1 -0.22, 옆으로 돈 화면, t=1~2s), 기준 화면 C(k1 -0.16, t=2~3s).
    pan_before: t=1.0~1.4s 는 B 보다 덜 돈 화면(같은 k1) — 슛 화면(1.5s) 바로 앞 화면.
    pan_after: t=2.0~2.4s 는 B 보다 더 돈 화면(같은 k1) — 슛 화면 바로 뒤 화면 (C 는 2.5s~)."""
    from test_lens import distorted_scene

    raw_a, _, lens_a, Ha = distorted_scene(-0.10, shift=(0.0, 0.0))
    raw_b, _, lens_b, Hb = distorted_scene(-0.22, shift=(-90.0, 15.0))
    raw_b0 = distorted_scene(-0.22, shift=(-60.0, 10.0))[0] if pan_before else raw_b
    raw_c, _, lens_c, Hc = distorted_scene(-0.16, shift=(40.0, -10.0))
    raw_b1 = distorted_scene(-0.22, shift=(-115.0, 20.0))[0] if pan_after else raw_c
    video = tmp_path / "zoom.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    for i in range(30):
        w.write(raw_a if i < 10 else raw_b0 if i < 15 else raw_b if i < 20 else raw_b1 if i < 25 else raw_c)
    w.release()
    calibs = []
    for name, t, H, lens in [("A", 0.0, Ha, lens_a), ("C", 2.5, Hc, lens_c)]:
        p = tmp_path / f"anchor_{name}.json"
        p.write_text(json.dumps({"spec": "FIBA", "t_sec": t, "H_court_to_image": H.tolist(), "lens": lens.as_dict()}))
        calibs.append(str(p))
    return video, calibs, lens_b, Hb


def test_frame_fit_votes_prefer_spot_where_anchors_agree(tmp_path):
    """일치율만으로는 맞는 H 와 틀린 H 가 갈리지 않는다 (실제 KBA D201: 틀린 H 0.77~0.87). 서로 다른 기준 화면에서 출발해
    같은 코트 자리로 모인 후보가 많은 쪽을 고른다 — 한 기준 화면에서만 나온, 일치율이 조금 더 높은 엉뚱한 자리는 버린다."""
    from gtt.lens import Lens

    video, calibs, lens_b, Hb = _ff_video(tmp_path)
    ff = cli._FrameFitter.__new__(cli._FrameFitter)
    ff.spec, ff.graphics_raw, ff.w, ff.h = FIBA, None, 1280, 720
    ff.agree_m, ff.min_score, ff.per_anchor = 0.3, 0.65, 4
    ff._lenses, ff._ign, ff.key_colors = {}, {}, None
    raw = Video(str(video)).frame_at(1.5)
    T = np.array([[1, 0, 1.2], [0, 1, 0.0], [0, 0, 1]])  # 코트에서 1.2m 옮겨진 자리
    right = {"k": -0.22, "H": Hb, "sup": (8, 7, 0), "ok": True, "inliers": 300}
    cands = [dict(right, anchor="A", score=0.86), dict(right, anchor="C", score=0.85),
             {"k": -0.22, "anchor": "D", "H": Hb @ T, "score": 0.90, "sup": (8, 7, 0), "ok": True, "inliers": 500}]
    best, info, members = ff.choose(raw, cands)
    assert best["anchor"] in ("A", "C") and info["votes"] == 2 and info["routes"] == 3
    assert info["rival_votes"] == 1 and info["rival_score"] == 0.9 and 1.0 < info["rival_gap_m"] < 1.4
    assert sorted(m["anchor"] for m in members) == ["A", "C"]
    assert isinstance(ff.lens_of(-0.22), Lens)


def test_judge_shots_judges_each_shot_on_its_own_frame_and_resumes(tmp_path, capsys, monkeypatch):
    """슛마다 그 화면에서 k1·H 를 따로 맞춰 판정한다 (추적 없이). 두 기준 화면이 같은 자리로 모이면 votes 2.
    끝난 슛은 다시 돌릴 때 건너뛴다 (데스크톱 PC 가 꺼져도 이어서)."""
    video, calibs, lens_b, Hb = _ff_video(tmp_path)
    th = np.radians(40)

    def foot(dd):
        x, y = 1.575 + dd * np.cos(th), 7.5 + dd * np.sin(th)
        return lens_b.distort_pts([HG.court_to_image(Hb, x, y)])[0]

    u3, v3 = foot(FIBA.three_radius + 0.4 + FIBA.foot_reach)
    u2, v2 = foot(FIBA.three_radius - 0.8 + FIBA.foot_reach)
    shots = tmp_path / "shots.csv"
    with open(shots, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["t_sec", "u", "v", "side", "zone", "team"])
        wr.writeheader()
        wr.writerow({"t_sec": 1.5, "u": f"{u3:.1f}", "v": f"{v3:.1f}", "side": "left", "zone": "", "team": "home"})
        wr.writerow({"t_sec": 1.5, "u": f"{u2:.1f}", "v": f"{v2:.1f}", "side": "left", "zone": "", "team": "away"})
        wr.writerow({"t_sec": 1.6, "u": "", "v": "", "side": "left", "zone": "", "team": "home"})  # 좌표 없음
    out = tmp_path / "judged.csv"
    args = ["judge-shots", "--shots", str(shots), "--video", str(video), "--calib", calibs[0], "--calib", calibs[1],
            "--no-graphics-mask", "--k-min", "-0.28", "--k-max", "-0.16", "--k-step", "0.06", "--out", str(out),
            "--img-dir", str(tmp_path / "img")]
    cli.main(args)
    txt = capsys.readouterr().out
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [r["points"] for r in rows] == ["3", "2", ""], txt
    assert abs(float(rows[0]["margin_m"]) - 0.4) < 0.1 and abs(float(rows[1]["margin_m"]) + 0.8) < 0.1, txt
    assert rows[0]["h_source"] == "frame-fit" and rows[0]["ff_votes"] == "2" and rows[0]["ff_split"] == "False", txt
    assert abs(float(rows[0]["ff_k1"]) - (-0.22)) < 0.035
    assert (tmp_path / "img" / "shot_1_50.jpg").exists() and (tmp_path / "img" / "shot_1_50.json").exists()
    assert float(rows[0]["pre_motion"]) < 1.0  # 카메라가 멈춘 화면 (기준 화면→슛 화면 전환 한 번은 중앙값이 무시)
    # 다시 돌리면 끝난 슛은 다시 맞추지 않는다
    monkeypatch.setattr(cli._FrameFitter, "candidates", lambda self, raw, **kw: (_ for _ in ()).throw(AssertionError("refit")))
    cli.main(args)
    rows2 = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [r["points"] for r in rows2] == ["3", "2", ""]


def test_judge_shots_calib_only_saves_fit_for_shots_without_foot(tmp_path, capsys):
    """--calib-only: 발이 없는 야투 줄(슛 시각만 — 샷클록으로 짐작한 것)도 그 화면 코트를 맞춰 shot_<t>.json 을 남긴다
    (auto-foot --calib-dir 가 림 자리·코트 밖 판정에 씀). 판정은 비워 둔다. 자유투 줄은 건너뛴다."""
    video, calibs, lens_b, Hb = _ff_video(tmp_path)
    shots = tmp_path / "shots.csv"
    with open(shots, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["t_sec", "u", "v", "side", "zone", "team"])
        wr.writeheader()
        wr.writerow({"t_sec": 1.6, "u": "", "v": "", "side": "left", "zone": "", "team": "home"})
        wr.writerow({"t_sec": 1.7, "u": "", "v": "", "side": "left", "zone": "FT", "team": "home"})
    out = tmp_path / "judged.csv"
    cli.main(["judge-shots", "--shots", str(shots), "--video", str(video), "--calib", calibs[0], "--calib", calibs[1],
              "--no-graphics-mask", "--k-min", "-0.28", "--k-max", "-0.16", "--k-step", "0.06", "--out", str(out),
              "--img-dir", str(tmp_path / "img"), "--calib-only"])
    txt = capsys.readouterr().out
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert rows[0]["h_source"] == "frame-fit" and rows[0].get("points", "") == "", txt
    d = json.loads((tmp_path / "img" / "shot_1_60.json").read_text(encoding="utf-8"))
    assert np.allclose(np.array(d["H_court_to_image"]) / d["H_court_to_image"][2][2], Hb / Hb[2, 2], atol=0.05) or \
        HG.h_distance(np.array(d["H_court_to_image"]), Hb, (720, 1280)) < 5
    assert not (tmp_path / "img" / "shot_1_70.json").exists()


def test_basket_side_of_anchor_view():
    """기준 화면에 보이는 골대 쪽: 한쪽 골대만 보이면 그쪽, 코트 전체가 보이면 None (judge-shots 가 공격 골대 쪽 기준 화면만 씀)."""
    def H_of(scale, shift_px):
        return np.array([[scale, 0, shift_px], [0, scale, 40.0], [0, 0, 1.0]])

    shape = (720, 1280, 3)
    assert cli._basket_side(H_of(80, 0), shape, FIBA) == "left"
    assert cli._basket_side(H_of(80, -1100), shape, FIBA) == "right"
    assert cli._basket_side(H_of(40, 50), shape, FIBA) is None


def test_judge_shots_carries_fit_from_neighbouring_frame(tmp_path, capsys, monkeypatch):
    """슛 화면에서 기준 화면들이 한 자리로 모이지 않으면(선수에 라인이 가림 등) 바로 옆 화면에서 맞춘 것을 화면 이동으로
    옮겨 와 판정한다 (h_source frame-fit-near, ff_near_s)."""
    video, calibs, lens_b, Hb = _ff_video(tmp_path, pan_before=True)
    th = np.radians(40)
    dd = FIBA.three_radius + 0.4 + FIBA.foot_reach
    u, v = lens_b.distort_pts([HG.court_to_image(Hb, 1.575 + dd * np.cos(th), 7.5 + dd * np.sin(th))])[0]
    shots = tmp_path / "shots.csv"
    with open(shots, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["t_sec", "u", "v", "side", "zone", "team"])
        wr.writeheader()
        wr.writerow({"t_sec": 1.5, "u": f"{u:.1f}", "v": f"{v:.1f}", "side": "left", "zone": "", "team": "home"})
    real = cli._FrameFitter.candidates
    calls = []

    def flaky(self, raw, side=None):
        calls.append(1)
        return [] if len(calls) == 1 else real(self, raw, side=side)  # 슛 화면만 못 맞춤

    monkeypatch.setattr(cli._FrameFitter, "candidates", flaky)
    out = tmp_path / "judged.csv"
    cli.main(["judge-shots", "--shots", str(shots), "--video", str(video), "--calib", calibs[0], "--calib", calibs[1],
              "--no-graphics-mask", "--k-min", "-0.28", "--k-max", "-0.16", "--k-step", "0.06", "--out", str(out)])
    txt = capsys.readouterr().out
    r = list(csv.DictReader(open(out, encoding="utf-8")))[0]
    assert r["h_source"] == "frame-fit-near" and r["ff_near_s"] == "-0.5" and r["ff_own_votes"] == "0", txt
    assert r["points"] == "3" and abs(float(r["margin_m"]) - 0.4) < 0.12, txt
    assert cli._near_offsets(1.0, 0.5) == [-0.5, 0.5, -1.0, 1.0]


def test_judge_shots_swaps_low_score_fit_when_neighbours_agree(tmp_path, capsys, monkeypatch):
    """슛 화면 일치율이 낮고(흐림·가림) 기준 화면들이 같이 틀린 자리로 모이면 투표로는 못 거른다 (실제 KBA D201 2153.5: 0.70,
    6/6, 먼 코너 한 줄 밀림 → 3점이 2점). --near-below: 일치율이 높은 앞뒤 화면 둘이 슛 화면으로 옮겨서 같은 자리로 모이고
    슛 화면 결과와 다르면 그것으로 판정한다. 옆 화면이 하나뿐이거나 일치율이 충분하면 바꾸지 않는다."""
    video, calibs, lens_b, Hb = _ff_video(tmp_path, pan_before=True, pan_after=True)
    th = np.radians(40)
    dd = FIBA.three_radius + 0.4 + FIBA.foot_reach
    u, v = lens_b.distort_pts([HG.court_to_image(Hb, 1.575 + dd * np.cos(th), 7.5 + dd * np.sin(th))])[0]
    shots = tmp_path / "shots.csv"
    with open(shots, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["t_sec", "u", "v", "side", "zone", "team"])
        wr.writeheader()
        wr.writerow({"t_sec": 1.5, "u": f"{u:.1f}", "v": f"{v:.1f}", "side": "left", "zone": "", "team": "home"})
    real = cli._FrameFitter.choose
    T = np.array([[1, 0, 1.2], [0, 1, 0.0], [0, 0, 1]])  # 코트에서 1.2m 밀린 자리
    calls = []

    def wrong_on_shot(self, raw, cands):
        calls.append(1)
        best, info, members = real(self, raw, cands)
        if len(calls) > 1 or best is None:
            return best, info, members
        bad = dict(best, H=best["H"] @ T, score=0.70)  # 슛 화면: 기준 화면 둘 다 같은 틀린 자리, 일치율 0.70
        return bad, info, [dict(m, H=m["H"] @ T, score=0.70) for m in members]

    monkeypatch.setattr(cli._FrameFitter, "choose", wrong_on_shot)
    base = ["judge-shots", "--shots", str(shots), "--video", str(video), "--calib", calibs[0], "--calib", calibs[1],
            "--no-graphics-mask", "--k-min", "-0.28", "--k-max", "-0.16", "--k-step", "0.06", "--no-motion", "--redo"]

    def run(*extra):
        calls.clear()
        out = tmp_path / f"judged{len(list(tmp_path.glob('judged*')))}.csv"
        cli.main(base + ["--out", str(out), *extra])
        return list(csv.DictReader(open(out, encoding="utf-8")))[0], capsys.readouterr().out

    r, txt = run()  # 기본(끔): 슛 화면 결과 그대로
    assert r["h_source"] == "frame-fit" and r["ff_near_why"] == "" and float(r["ff_score"]) == 0.7, txt
    r, txt = run("--near-below", "0.8")
    assert r["h_source"] == "frame-fit-near" and r["ff_near_why"] == "low_score", txt
    assert r["ff_near_s"] == "-0.5" and r["ff_near_agree"] == "2" and r["ff_own_score"] == "0.7", txt
    assert float(r["ff_own_gap_m"]) > 1.0 and float(r["ff_score"]) > 0.85, txt
    assert r["points"] == "3" and abs(float(r["margin_m"]) - 0.4) < 0.12, txt
    r, txt = run("--near-below", "0.6")  # 슛 화면 일치율이 기준 넘음 → 안 봄
    assert r["h_source"] == "frame-fit" and r["ff_near_why"] == "", txt
    r, txt = run("--near-below", "0.8", "--near-s", "0.5", "--near-agree", "3")  # 옆 화면 둘뿐 → 셋이 못 모임
    assert r["h_source"] == "frame-fit" and r["ff_near_why"] == "low_score_none", txt
    # 먼 쪽만 늘어난 H (림 가로줄에서 멀수록 y 로 7% 더): 화면 전체 격자점 중앙값으로는 0.3m 안이라 같은 자리로 보이지만
    # 발 자리는 0.3m 넘게 다르다 (실제 D201 2153.5: 발 자리 0.4m, 예전 앵커의 H 는 같은 화면 일치율 0.88~0.90)
    T = np.array([[1, 0, 0], [0, 1.07, -7.5 * 0.07], [0, 0, 1]])
    r, txt = run("--near-below", "0.8")
    assert r["h_source"] == "frame-fit-near" and r["ff_near_why"] == "low_score", txt
    assert float(r["ff_own_gap_m"]) <= 0.3 and float(r["ff_near_foot_m"]) > 0.15, txt
    assert r["points"] == "3" and abs(float(r["margin_m"]) - 0.4) < 0.12, txt
    r, txt = run("--near-below", "0.8", "--near-foot-m", "1.0")  # 발 자리를 안 보면(예전 규칙) 같은 자리로 봄
    assert r["h_source"] == "frame-fit" and r["ff_near_why"] == "low_score_same", txt


def test_calib_points_fits_view_from_clicked_landmarks(tmp_path, capsys):
    """주 카메라가 아닌 화면은 기준 화면과 특징점이 이어지지 않아, 보이는 코트 랜드마크 화소 좌표로 그 화면 H 를 바로 만든다.
    점이 6개 넘으면 렌즈 휨 k1 도 점만으로 찾는다. 결과는 shot --calib 에 그대로 쓴다."""
    from test_lens import distorted_scene

    raw, _, lens, Hc = distorted_scene(-0.14, shift=(30.0, -10.0))
    video = tmp_path / "low.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    for _ in range(10):
        w.write(raw)
    w.release()
    lm = landmarks(FIBA)
    names = ["L_key_baseline_bot", "L_key_baseline_top", "L_ft_bot", "L_ft_top", "L_corner3_arc_bot", "L_corner3_arc_top",
             "L_arc_top", "center"]
    args = ["calib-points", "--video", str(video), "--t", "0.5", "--no-graphics-mask", "--out", str(tmp_path / "c.json")]
    rng = np.random.default_rng(3)
    for n in names:
        u, v = lens.distort_pts([HG.court_to_image(Hc, *lm[n])])[0] + rng.normal(0, 0.7, 2)  # 사람이 찍은 듯 1px 안팎 오차
        args += ["--pt", f"{n}={u:.1f},{v:.1f}"]
    u, v = lens.distort_pts([HG.court_to_image(Hc, 20.0, 3.0)])[0]
    args += ["--pt", f"20,3={u:.1f},{v:.1f}"]  # 랜드마크 이름 대신 코트 좌표
    cli.main(args)
    txt = capsys.readouterr().out
    d = json.loads((tmp_path / "c.json").read_text())
    assert abs(d["lens"]["k1"] - (-0.14)) <= 0.03 and d["point_err_px"] < 2.0, txt
    assert (tmp_path / "c.jpg").exists() and len(d["points"]) == 9
    from gtt.lens import Lens

    lb, H = Lens(**d["lens"]), np.array(d["H_court_to_image"])
    for x, y in [(1.575 + 6.75, 7.5), (2.0, 1.5), (9.0, 13.0)]:
        p = lb.distort_pts([HG.court_to_image(H, x, y)])[0]
        q = lens.distort_pts([HG.court_to_image(Hc, x, y)])[0]
        assert np.hypot(*(p - q)) < 4.0, (x, y)
    th = np.radians(-35)
    dd = FIBA.three_radius + 0.35 + FIBA.foot_reach
    u, v = lens.distort_pts([HG.court_to_image(Hc, 1.575 + dd * np.cos(th), 7.5 + dd * np.sin(th))])[0]
    cli.main(["shot", "--calib", str(tmp_path / "c.json"), "--u", str(u), "--v", str(v), "--side", "left"])
    res = json.loads(capsys.readouterr().out)
    assert res["points"] == 3 and abs(res["margin_m"] - 0.35) < 0.1, res
    # 같은 점을 발끝으로 찍었다고 하면 신발 길이 가정(0.14m)을 빼지 않는다
    cli.main(["shot", "--calib", str(tmp_path / "c.json"), "--u", str(u), "--v", str(v), "--side", "left", "--foot", "toe"])
    res2 = json.loads(capsys.readouterr().out)
    assert abs(res2["margin_m"] - res["margin_m"] - FIBA.foot_reach) < 0.02 and res2["foot_point"] == "toe", res2
    # 흰 선에 다시 맞춰도 찍은 점에서 벗어나지 않는다
    cli.main(args + ["--refine", "--k-min", "-0.20", "--k-max", "-0.08", "--k-step", "0.06"])
    d2 = json.loads((tmp_path / "c.json").read_text())
    assert d2["point_err_px"] <= 6.0 and d2["line_score"] > 0.9, capsys.readouterr().out


def test_spec_fit_finds_painted_three_radius(tmp_path, capsys):
    """규격 JSON 의 3점 반지름이 칠한 아크와 다르면(실제 KBA D201: JSON 7.15m, 칠한 아크 6.75m) 캘리브레이션 화면에서 아크만
    그려 흰 선과 맞춰 보고 칠한 값을 찾는다. --out 은 그 값으로 고친 규격 JSON."""
    from test_lens import distorted_scene

    raw, _, lens, Hc = distorted_scene(-0.12)  # FIBA 6.75m 로 칠한 코트
    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    for _ in range(10):
        w.write(raw)
    w.release()
    calib = tmp_path / "c.json"
    calib.write_text(json.dumps({"spec": "gym", "t_sec": 0.5, "H_court_to_image": Hc.tolist(), "lens": lens.as_dict()}))
    spec = tmp_path / "gym.json"
    spec.write_text(json.dumps({"base": "FIBA", "three_radius": 7.15, "hidden": [[13.0, 0.0, 15.0, 1.0]]}))
    out = tmp_path / "gym2.json"
    cli.main(["spec-fit", "--video", str(video), "--calib", str(calib), "--spec", str(spec), "--no-graphics-mask",
              "--param", "three_radius=6.55:7.25:0.1", "--param", "key_width=4.7:5.1:0.2", "--out", str(out)])
    txt = capsys.readouterr().out
    d = json.loads(out.read_text())
    assert abs(d["three_radius"] - 6.75) < 1e-6 and abs(d["key_width"] - 4.9) < 1e-6, txt
    assert d["hidden"] == [[13.0, 0.0, 15.0, 1.0]] and d["base"] == "FIBA" and "hidden-lines" in txt
    assert cli._spec(str(out)).three_radius == 6.75


def test_spec_fit_not_fooled_by_anchor_fitted_with_wrong_arc(tmp_path, capsys):
    """실제 KBA D201: 칠한 아크는 6.75m 인데 앵커 H 를 7.15m 규격으로 맞춰서 H 가 아크에 맞게 늘어나 있었고(자유투 원 1.9~2.07m),
    그 H 로 재니 spec-fit 이 7.15 를 골랐다. 3점 줄을 빼고 림 중심 크기 찾기로 다시 맞춘 H 로 재면 6.75 를 고르고,
    --calib-out 은 앵커를 정답 자리로 다시 맞춘다 (그냥 다시 맞추면 0.3m 어긋난 채 멈춘다)."""
    import dataclasses

    painted = dataclasses.replace(FIBA, ft_circles=1.0)
    frame, Htrue = half_court_scene(painted)
    wrong = dataclasses.replace(FIBA, three_radius=7.15, hidden=((14.0, 0.0, 29.0, 15.0),))
    s, (rx, ry) = 6.75 / 7.15, FIBA.rim("left")
    S = np.array([[s, 0, rx * (1 - s)], [0, s, ry * (1 - s)], [0, 0, 1]])
    prep = HG.LinePrep(frame)
    Ha = HG.refine_best(frame, Htrue @ S, wrong, rounds=6, prep=prep)[0]  # 7.15m 규격으로 맞춘 앵커
    assert HG.court_shift_m(Htrue, Ha, frame.shape, FIBA) > 0.2
    plain = HG.refine_best(frame, Ha, dataclasses.replace(wrong, three_radius=6.75), rounds=6, prep=prep)[0]
    assert HG.court_shift_m(Htrue, plain, frame.shape, FIBA) > 0.2  # 고친 규격으로 그냥 다시 맞추면 제자리

    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    for _ in range(10):
        w.write(frame)
    w.release()
    calib = tmp_path / "anchor.json"
    calib.write_text(json.dumps({"spec": "gym", "t_sec": 0.5, "H_court_to_image": Ha.tolist()}))
    spec = tmp_path / "gym.json"
    spec.write_text(json.dumps({"base": "FIBA", "three_radius": 7.15, "ft_circles": 1, "hidden": [[14.0, 0.0, 29.0, 15.0]]}))
    args = ["spec-fit", "--video", str(video), "--calib", str(calib), "--spec", str(spec), "--no-graphics-mask",
            "--param", "three_radius=6.65:7.25:0.1"]
    cli.main(args + ["--keep-h", "--out", str(tmp_path / "keep.json")])
    assert json.loads((tmp_path / "keep.json").read_text())["three_radius"] > 6.95  # 늘어난 H 로 재면 옛 값 쪽 (순환)
    out, cdir = tmp_path / "gym2.json", tmp_path / "refit"
    cli.main(args + ["--out", str(out), "--calib-out", str(cdir)])
    txt = capsys.readouterr().out
    assert abs(json.loads(out.read_text())["three_radius"] - 6.75) < 1e-6, txt
    d = json.loads((cdir / "anchor.json").read_text())
    assert d["made_by"] == "spec-fit" and d["spec"] == "gym2" and d["t_sec"] == 0.5
    assert HG.court_shift_m(Htrue, np.array(d["H_court_to_image"]), frame.shape, FIBA) < 0.05, txt


def test_frame_fit_uses_anchor_from_another_video(tmp_path, capsys):
    """같은 체육관 다른 경기(실제 KBA: 한 라운드 6경기가 같은 체육관·주 카메라)는 앞 경기의 기준 화면을 그대로 쓴다:
    캘리브레이션 JSON 의 "video" (JSON 폴더 기준 상대 경로도 됨) 에서 기준 화면을 읽는다."""
    from test_lens import distorted_scene

    from gtt.lens import Lens

    raw_a, _, lens_a, Ha = distorted_scene(-0.10, shift=(0.0, 0.0))
    raw_b, _, lens_b, Hb = distorted_scene(-0.22, shift=(-90.0, 15.0))
    for name, frames in (("game1.avi", [raw_a] * 10), ("game2.avi", [raw_b] * 10)):
        w = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
        for f in frames:
            w.write(f)
        w.release()
    calib = tmp_path / "anchor.json"
    calib.write_text(json.dumps({"spec": "FIBA", "t_sec": 0.0, "video": "game1.avi", "H_court_to_image": Ha.tolist(),
                                 "lens": lens_a.as_dict()}))
    out = tmp_path / "ff"
    cli.main(["frame-fit", "--video", str(tmp_path / "game2.avi"), "--calib", str(calib), "--t", "0.5",
              "--no-graphics-mask", "--k-min", "-0.30", "--k-max", "-0.04", "--k-step", "0.06", "--out-dir", str(out)])
    txt = capsys.readouterr().out
    d = json.loads((out / "frame_0_50.json").read_text())
    assert d["line_score"] >= 0.9, txt
    lb, H = Lens(**d["lens"]), np.array(d["H_court_to_image"])
    for x, y in [(1.575 + 6.0, 7.5), (3.0, 2.0), (8.0, 13.0)]:
        p = lb.distort_pts([HG.court_to_image(H, x, y)])[0]
        q = lens_b.distort_pts([HG.court_to_image(Hb, x, y)])[0]
        assert np.hypot(*(p - q)) < 4.0, (x, y)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"t_sec": 0.0, "video": "nope.avi", "H_court_to_image": Ha.tolist()}))
    with pytest.raises(SystemExit):
        cli.main(["frame-fit", "--video", str(tmp_path / "game2.avi"), "--calib", str(bad), "--t", "0.5", "--no-graphics-mask"])


def test_pre_motion_separates_still_free_throw_from_live_play(tmp_path):
    """자유투는 카메라·선수가 멈춰 있고 경기 중 슛은 카메라가 따라 움직인다: 슛 앞 2초 화면 움직임(pre_motion)이 갈린다."""
    rng = np.random.default_rng(0)
    big = cv2.GaussianBlur(rng.integers(0, 255, (720, 1800, 3), dtype=np.uint8), (9, 9), 0)
    for name, dx in (("still.avi", 0), ("pan.avi", 12)):
        w = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
        for i in range(40):
            w.write(np.ascontiguousarray(big[:, i * dx:i * dx + 1280]))
        w.release()
    still = cli._pre_motion(Video(str(tmp_path / "still.avi")), 3.0)
    pan = cli._pre_motion(Video(str(tmp_path / "pan.avi")), 3.0)
    assert still < 1.0 and pan > 5.0, (still, pan)


def test_spec_fit_joint_finds_arc_center_and_radius(tmp_path, capsys):
    """아크 꼭대기가 규격보다 멀면 반지름이 큰 건지 아크 가운데(림 자리)가 먼 건지 따로 재서는 못 가른다 (실제 D201: 따로 재니
    6.95m). --joint 는 3점 반지름 × 림 위치를 함께 재고, 노차지 반원(가운데 = 림 자리)도 림 위치 재기에 쓴다."""
    import dataclasses

    painted = dataclasses.replace(FIBA, rim_from_baseline=1.775, ft_circles=2.0, no_charge=1.0)
    frame, Htrue = half_court_scene(painted)
    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    for _ in range(10):
        w.write(frame)
    w.release()
    calib = tmp_path / "anchor.json"
    calib.write_text(json.dumps({"t_sec": 0.5, "H_court_to_image": Htrue.tolist()}))
    spec = tmp_path / "gym.json"
    spec.write_text(json.dumps({"base": "FIBA", "three_radius": 7.15, "ft_circles": 2, "no_charge": 1,
                                "hidden": [[14.0, 0.0, 29.0, 15.0]]}))
    out = tmp_path / "gym2.json"
    cli.main(["spec-fit", "--video", str(video), "--calib", str(calib), "--spec", str(spec), "--no-graphics-mask", "--joint",
              "--param", "three_radius=6.65:7.25:0.1", "--param", "rim_from_baseline=1.475:1.875:0.1", "--out", str(out)])
    txt = capsys.readouterr().out
    d = json.loads(out.read_text())
    assert abs(d["three_radius"] - 6.75) < 1e-6 and abs(d["rim_from_baseline"] - 1.775) < 1e-6, txt
    assert "줄별 px 후" in txt and "노차지" in txt and "자유투 원" in txt
