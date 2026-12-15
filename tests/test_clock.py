import csv

import cv2
import numpy as np

from gtt import cli
from gtt import clock as CK


def _clock_video(path, fps=10, dur=60):
    """640x360. 시계 칸 [480, 320, 120, 30]. 0~20s 감, 20~40s 멈춤(자유투), 40~45s 스코어버그 없음(리플레이), 45~60s 감."""
    rng = np.random.default_rng(0)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (640, 360))
    remain = 600.0
    for i in range(int(dur * fps)):
        t = i / fps
        img = np.full((360, 640, 3), (60, 110, 150), np.uint8)
        cv2.circle(img, (int(100 + 4 * t) % 640, 150), 20, (255, 255, 255), -1)  # 화면 속 움직임 (시계와 상관없음)
        if 40 <= t < 45:
            img[320:350, 480:600] = rng.integers(0, 255, (30, 120, 3), dtype=np.uint8)
        elif 27 <= t < 28.5:  # 자유투 사이 어두운 전환 화면: 시계 칸 자리가 어둡기만 하고 숫자가 없음
            img[:] = (88, 28, 18)
        else:
            img[318:352, 470:610] = (90, 30, 20)
            s = int(remain)
            cv2.putText(img, f"{s // 60}:{s % 60:02d}", (490, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if t < 20 or t >= 45:
            remain -= 1 / fps
        w.write(img)
    w.release()


def test_clock_track_and_ft_guess(tmp_path, capsys):
    """시계 칸이 1초 사이 바뀌면 감(R), 그대로면 멈춤(S), 스코어버그가 없으면 '?'. 점수판이 바뀐 시각 앞(최소 3초 늦음)
    5초 동안 시계가 멈춰 있었으면 자유투, 가고 있었으면 야투 — 점수 차는 보지 않는다."""
    video = tmp_path / "clock.avi"
    _clock_video(video)
    out = tmp_path / "clock.csv"
    cli.main(["clock-track", "--video", str(video), "--roi", "480,320,120,30", "--ref-size", "640x360", "--out", str(out)])
    ts, st = CK.load(out)
    assert set(st[(ts > 3) & (ts < 19)]) == {"R"}
    stop = (ts > 22) & (ts < 39.5) & ~((ts >= 27) & (ts < 30))
    assert set(st[stop]) == {"S"}
    assert "R" not in set(st[(ts >= 27) & (ts < 30)])  # 숫자 없는 어두운 화면은 '?' (감으로 보면 자유투를 야투로 봄)
    assert set(st[(ts > 40.5) & (ts < 44.5)]) == {"?"}
    assert set(st[(ts > 47) & (ts < 59)]) == {"R"}
    events = tmp_path / "events.csv"
    rows = [  # 점수판이 바뀐 시각, 사람이 찍은 슛 순간, 라벨
        (18.0, 14.0, ""),  # 야투: 들어갈 때 시계가 감
        (36.0, 32.0, "FT"),  # 자유투 1구
        (41.5, 38.0, "FT"),  # 마지막 자유투 (점수판이 바뀔 때는 스코어버그가 안 보임)
        (56.0, 51.0, ""),
    ]
    with open(events, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["t_sec", "shot_t", "team", "zone"])
        wr.writeheader()
        for te, tsht, z in rows:
            wr.writerow({"t_sec": te, "shot_t": tsht, "team": "home", "zone": z})
    res = tmp_path / "ft.csv"
    cli.main(["ft-guess", "--clock", str(out), "--events", str(events), "--shot-col", "shot_t", "--out", str(res)])
    txt = capsys.readouterr().out
    got = list(csv.DictReader(open(res, encoding="utf-8-sig")))
    assert [r["ft_guess"] for r in got] == ["FG", "FT", "FT", "FG"], txt
    assert [r["clock_at_shot"] for r in got] == ["R", "S", "S", "R"], txt
    assert "맞음 4/4" in txt
    assert len(got[0]["clock_seq"]) == 36 and got[1]["clock_seq"][30 - 4] == "S"


def test_made_moment_from_shot_clock_stop_while_game_clock_runs():
    """공이 들어가면 샷클록이 바뀌고 서지만 경기 시계는 간다: 점수판 변화(t_event) 앞에서 가장 늦은 '경기 R, 샷클록 R→S'."""
    from gtt import clock as CK

    ts = np.arange(0.0, 60.0, 0.5)
    game = np.array(["R"] * len(ts))
    shot = np.array(["R"] * len(ts))
    shot[(ts >= 21.0) & (ts < 24.0)] = "S"  # 20초에 들어감 → 21초부터 S (1초 앞 화면과 비교), 24초 스로인
    shot[(ts >= 41.0) & (ts < 45.0)] = "S"  # 40초 파울: 둘 다 멈춤
    game[(ts >= 41.0) & (ts < 45.0)] = "S"
    f = CK.made_moment(ts, game, ts, shot, t_event=25.0)
    assert f["made_how"] == "game_run" and f["made_t"] == 20.0 and f["made_lag"] == 5.0
    # 둘 다 멈춘 것뿐이면 both_stop 을 켰을 때만 (4쿼터 마지막 2분; 기본은 파울과 헷갈려 비움)
    f = CK.made_moment(ts, game, ts, shot, t_event=46.0, max_lag=8.0, both_stop=True)
    assert f["made_how"] == "both_stop" and f["made_t"] == 40.0
    assert CK.made_moment(ts, game, ts, shot, t_event=46.0, max_lag=8.0)["made_how"] == "none"
    # 0.5초짜리 가짜 멈춤은 빼고 그 앞의 진짜 멈춤
    shot2 = shot.copy()
    shot2[ts == 23.0] = "S"
    shot2[ts == 24.0] = "R"
    shot2[ts == 25.0] = "S"  # 25.0 한 칸만 S
    f = CK.made_moment(ts, game, ts, shot2, t_event=28.0)
    assert f["made_t"] == 20.0, f
    # 창 끝(hi)에 걸린 멈춤도 길이는 전체 기록에서 잰다: 점수판이 멈춤 시작 2.5초 뒤 바뀌면 창 안엔 한 칸뿐
    f = CK.made_moment(ts, game, ts, shot, t_event=23.0, min_lag=2.0)
    assert f["made_t"] == 20.0, f
    # 앞 득점이 쓴 멈춤은 못 씀
    assert CK.made_moment(ts, game, ts, shot, t_event=25.0, used=[20.0])["made_how"] == "none"
    # 창 안에 없으면 비움
    assert CK.made_moment(ts, game, ts, shot, t_event=10.0)["made_how"] == "none"


def test_shot_moment_cli(tmp_path, capsys):
    """shot-moment: 야투 득점마다 들어간 순간·슛 시각(들어간 순간 - 1초), 자유투 줄은 건너뜀, 사람이 찍은 슛 시각과 차이."""
    import csv

    from gtt import cli

    ts = np.arange(0.0, 60.0, 0.5)
    shot = ["S" if 21.0 <= t < 24.0 else "R" for t in ts]
    for name, st in (("g.csv", ["R"] * len(ts)), ("s.csv", shot)):
        with open(tmp_path / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["t_sec", "state"])
            w.writeheader()
            for t, s in zip(ts, st):
                w.writerow({"t_sec": t, "state": s})
    with open(tmp_path / "ev.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t_event", "ft_guess", "t_sec"])
        w.writeheader()
        w.writerow({"t_event": "", "ft_guess": "FG", "t_sec": ""})  # 시각 빈 줄도 출력에서 제자리
        w.writerow({"t_event": 25.0, "ft_guess": "FG", "t_sec": 17.8})
        w.writerow({"t_event": 50.0, "ft_guess": "FT", "t_sec": ""})
    out = tmp_path / "o.csv"
    cli.main(["shot-moment", "--game-clock", str(tmp_path / "g.csv"), "--shot-clock", str(tmp_path / "s.csv"),
              "--events", str(tmp_path / "ev.csv"), "--time-col", "t_event", "--ft-col", "ft_guess", "--label-col", "t_sec",
              "--out", str(out)])
    txt = capsys.readouterr().out
    rows = list(csv.DictReader(open(out, encoding="utf-8-sig")))
    assert [r["t_event"] for r in rows] == ["", "25.0", "50.0"]
    assert float(rows[1]["made_t"]) == 20.0 and float(rows[1]["shot_t"]) == 18.0 and float(rows[1]["shot_t_err"]) == 0.2, txt
    assert rows[2].get("made_t", "") == ""
    assert "0.5초 안 1/1" in txt


def test_states_bright_background_clock(tmp_path):
    """밝은 금색 바탕 칸(KBA 샷클록)은 밝은 화소가 80% 넘어 기본 조건으로는 늘 '안 보임' — ink 범위를 넓히면 감·멈춤을 잰다."""
    crops, ts = [], []
    for i in range(20):
        c = np.full((36, 52), 200, np.uint8)  # 금색 바탕 (회색으로 200)
        v = 24 - i // 2 if i < 10 else 19  # 0~9: 1초에 1씩 줄어듦, 10~: 멈춤
        cv2.putText(c, str(v), (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 20, 2)
        crops.append(c)
        ts.append(i * 0.5)
    assert all(r["state"] == "?" for r in CK.states(ts, crops))
    st = [r["state"] for r in CK.states(ts, crops, ink_min=0.5, ink_max=0.97)]
    assert st[4] == "R" and st[15] == "S", st


def test_gate_answers_only_confident_rows(tmp_path, capsys):
    import csv
    from gtt import cli
    rows = [  # t, ft, court_points, truth, auto_why, team, perp, margin
        ("10", "FG", "2", "2", "flight3d", "same", "0.3", "-1.5"),   # 답함, 맞음
        ("20", "FG", "3", "2", "flight", "same", "0.2", "0.8"),      # 2D 길이라 넘김 (틀릴 뻔)
        ("30", "FG", "3", "3", "flight3d", "same", "0.4", "0.1"),    # 3점인데 라인 가까움 → 넘김
        ("40", "FT", "", "1", "", "", "", ""),                       # 자유투 1점
        ("50", "FG", "", "2", "", "", "", ""),                       # 판정 없음 → 넘김
        ("60", "FG", "2", "2", "flight3d", "unknown", "0.1", "-3"),  # 팀 모름 → 넘김
        ("70", "FG", "3", "3", "flight3d", "same", "", "1.2"),       # perp 빔 → 넘김
    ]
    p = tmp_path / "judged.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_sec", "ft_guess", "court_points", "truth", "auto_why", "auto_team_match", "auto_ray_perp_m", "margin_m"])
        w.writerows(rows)
    out = tmp_path / "gated.csv"
    cli.main(["gate", "--judged", str(p), "--ft-col", "ft_guess", "--truth-col", "truth", "--need-why", "flight3d",
              "--need-team", "same", "--max-perp", "0.5", "--min-margin3", "0.3", "--out", str(out)])
    got = {r["t_sec"]: (r["gate"], r["gate_why"], r["gate_points"]) for r in csv.DictReader(open(out, encoding="utf-8-sig"))}
    assert got["10"] == ("answer", "ok", "2")
    assert got["20"] == ("handover", "why_flight", "")
    assert got["30"] == ("handover", "margin3", "")
    assert got["40"] == ("answer", "ft", "1")
    assert got["50"] == ("handover", "no_points", "")
    assert got["60"] == ("handover", "team_unknown", "")
    assert got["70"] == ("handover", "perp", "")
    msg = capsys.readouterr().out
    assert "답한 것 맞음 2 틀림 0" in msg and "다 2점이라 적으면 1 맞음" in msg
    # --min-votes 는 judge-shots 가 적는 ff_votes 를 읽음
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_sec", "court_points", "ff_votes"])
        w.writerows([("1", "2", "3"), ("2", "2", "1")])
    cli.main(["gate", "--judged", str(p), "--min-votes", "2", "--out", str(out)])
    got = {r["t_sec"]: r["gate"] for r in csv.DictReader(open(out, encoding="utf-8-sig"))}
    assert got == {"1": "answer", "2": "handover"}
