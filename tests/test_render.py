import json
import subprocess

import numpy as np

from karaoke_maker.lyrics import Line, Word
from karaoke_maker.render import SUNG, Scene, render, wrap

SIZE = (640, 360)


def scene(**kw):
    return Scene([Line([Word(5, 6, "Hello"), Word(6.5, 7, "world")]), Line([Word(7.2, 8, "Again")]), Line([Word(20, 21, "Later")])], SIZE, **kw)


def yellow(frame: bytes) -> int:
    pixels = np.frombuffer(frame, np.uint8).reshape(SIZE[1], SIZE[0], 3).astype(int)[SIZE[1] // 4 :]
    return int((np.abs(pixels - SUNG).sum(axis=2) < 40).sum())


def test_words_fill_as_they_are_sung():
    s = scene()
    before, during, paused, still_paused, after = (yellow(s.frame(t)) for t in (4.9, 5.5, 6.1, 6.4, 7.0))
    assert before == 0 < during < paused < after
    assert paused == still_paused


def test_frame_does_not_depend_on_what_was_drawn_before():
    a, b = scene(), scene()
    a.frame(5.5)
    a.frame(18)
    assert a.frame(6.8) == b.frame(6.8)


def test_column_reaches_a_line_by_the_time_it_is_sung():
    s = scene()
    assert s.focus(5.5)[0] == 0
    assert s.focus(7.2)[0] == 1
    assert s.focus(17)[0] == 1
    assert s.focus(20) == (2, s.centres[2])


def test_countdown_only_after_long_breaks():
    s = scene()
    assert [s.countdown(t) for t in (1, 2.5, 3.5, 4.5, 7.1, 16, 19.5, 30)] == [0, 3, 2, 1, 0, 0, 1, 0]


def test_wrap_evens_rows():
    assert wrap([10, 10], 1, 100) == [range(0, 2)]
    assert wrap([30, 30, 30, 10], 1, 95) == [range(0, 2), range(2, 4)]
    assert wrap([200, 10], 1, 100) == [range(0, 1), range(1, 2)]


def test_render_writes_video_with_sound(tmp_path):
    sound = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=440:d=10", str(sound)], check=True)
    out = tmp_path / "v.mp4"
    render(scene(title="T", artist="A"), sound, out, 5, 2)
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "json", str(out)], capture_output=True, check=True)
    streams = {s["codec_type"]: float(s["duration"]) for s in json.loads(probe.stdout)["streams"]}
    assert set(streams) == {"video", "audio"}
    assert all(abs(d - 2) < 0.1 for d in streams.values())
    assert [p.name for p in tmp_path.glob(".*")] == []
