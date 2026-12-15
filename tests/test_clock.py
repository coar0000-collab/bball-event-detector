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
