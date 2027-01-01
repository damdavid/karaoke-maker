import http.client
import json
import sys
import threading
import time
from urllib.parse import quote

import numpy as np
import pytest
import soundfile as sf

from karaoke_maker import job, separation, server


class Client:
    def __init__(self, port):
        self.port = port

    def __call__(self, method, path, body=None, headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        sent = {"X-Karaoke": "1", **({"Host": host} if host else {}), **(headers or {})}
        if isinstance(body, (dict, list)):
            body = json.dumps(body)
        c.request(method, path, body, sent)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r, json.loads(data) if r.getheader("Content-Type") == "application/json" else data


@pytest.fixture
def web(tmp_path):
    s = server.make_server(tmp_path, 0)
    threading.Thread(target=s.serve_forever, args=(0.01,), daemon=True).start()
    client = Client(s.server_address[1])
    client.root, client.library = tmp_path, s.RequestHandlerClass.library
    yield client
    client.library.cancel()
    s.shutdown()
    s.server_close()


@pytest.fixture
def ready(web):
    """A song made on the command line: its file, its stems and its timing."""
    (web.root / "tune.mp3").write_bytes(b"sound")
    d = web.root / "tune-karaoke"
    (d / "stems").mkdir(parents=True)
    (d / "stems" / "stems.json").write_text(json.dumps({"recipe": separation.RECIPE}))
    (d / "lyrics.lrc").write_text("[00:01.00]<00:01.00>One <00:01.50>two <00:02.00>\n[00:03.00]<00:03.00>Three <00:04.00>\n")
    rng = np.random.default_rng(0)
    stems = {name: rng.normal(0, 0.05, (separation.RATE * 2, 2)).astype(np.float32) for name in separation.STEMS}
    job.write_preview(stems, d)
    return web


def finish(web):
    for _ in range(200):
        _, data = web("GET", "/api/job")
        if data["job"] and not data["job"]["running"]:
            return data["job"]
        time.sleep(0.05)
    raise AssertionError("the job did not end")


def fake_job(monkeypatch, code):
    real = server.subprocess.Popen
    monkeypatch.setattr(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, "-c", code, *cmd[3:]], **kw))


def test_page_is_served_and_unknown_paths_are_not(web):
    for path, kind in (("/", "text/html"), ("/app.js", "text/javascript"), ("/style.css", "text/css")):
        r, data = web("GET", path)
        assert r.status == 200 and r.getheader("Content-Type").startswith(kind) and data
    assert web("GET", "/../pyproject.toml")[0].status == 404


def test_other_sites_cannot_use_it(ready):
    assert ready("GET", "/api/songs", host="evil.example")[0].status == 403
    assert ready("POST", "/api/cancel", headers={"X-Karaoke": "0"})[0].status == 403


def test_a_command_line_song_is_listed_with_its_timing(ready):
    assert ready("GET", "/api/songs")[1]["songs"] == ["tune-karaoke"]
    _, song = ready("GET", "/api/songs/tune-karaoke")
    assert song["ready"] and song["preview"] and not song["stale"]
    assert song["lyrics"] == "One two\nThree"
    assert [w["text"] for w in song["lines"][0]] == ["One", "two"]


def test_tracks_from_an_older_version_are_made_again(ready):
    (ready.root / "tune-karaoke" / "stems" / "stems.json").write_text("{}")
    _, song = ready("GET", "/api/songs/tune-karaoke")
    assert song["ready"] and not song["preview"]


def test_files_are_limited_to_the_songs_own(ready):
    (ready.root / "secret-karaoke").mkdir()
    for path in ("song.json", quote("../../tune.mp3", safe=""), "stems.json"):
        assert ready("GET", f"/api/songs/tune-karaoke/files/{path}")[0].status == 404
    for name in ("secret-karaoke", "..", quote("../" + ready.root.name + "/tune-karaoke", safe="")):
        assert ready("GET", f"/api/songs/{name}")[0].status == 404


def test_part_of_a_file(ready):
    (ready.root / "tune-karaoke" / "karaoke.mp4").write_bytes(b"0123456789")
    path = "/api/songs/tune-karaoke/files/karaoke.mp4"
    for asked, want, where in (("bytes=2-4", b"234", "bytes 2-4/10"), ("bytes=7-", b"789", "bytes 7-9/10"), ("bytes=-2", b"89", "bytes 8-9/10")):
        r, data = ready("GET", path, headers={"Range": asked})
        assert (r.status, data, r.getheader("Content-Range")) == (206, want, where)
    assert ready("GET", path, headers={"Range": "bytes=50-"})[0].status == 416
    r, data = ready("GET", path + "?download")
    assert data == b"0123456789" and "tune (karaoke).mp4" in r.getheader("Content-Disposition")


def test_settings_are_checked_and_kept(ready):
    path = "/api/songs/tune-karaoke"
    assert ready("PUT", path, {"backing": 0.5, "title": " Tune "})[1]["backing"] == 0.5
    assert ready("GET", path)[1]["title"] == "Tune"
    for bad in ({"backing": 9}, {"backing": True}, {"size": "huge"}, {"audio": "/etc/passwd"}, {"background": "/etc/passwd"}, {"language": "--x"}, []):
        assert ready("PUT", path, bad)[0].status == 400


def test_edited_timing_is_saved(ready):
    path = "/api/songs/tune-karaoke/lines"
    _, song = ready("PUT", path, [[{"start": 5, "end": 6, "text": "later"}], [{"start": 1.25, "end": 2, "text": "<00:09.00>first"}]])
    assert [[w["text"] for w in line] for line in song["lines"]] == [["00:09.00first"], ["later"]]
    assert (ready.root / "tune-karaoke" / "lyrics.lrc").read_text().startswith("[00:01.25]")
    for bad in ([], [[{"text": "x"}]], "no", [[{"start": "nan", "end": 1, "text": "x"}]]):
        assert ready("PUT", path, bad)[0].status == 400


def test_new_song_from_a_file(web, monkeypatch):
    code = "import sys,json;s=json.load(sys.stdin);m='@@karaoke ';print('noise');print(m+json.dumps({'stage':'Working'}));print(m+json.dumps({'set':{'artist':s['audio']}}))"
    fake_job(monkeypatch, code)
    body = json.dumps({"lyrics": "La la", "filename": "../My: Song.mp3"}).encode() + b"\n" + b"\n\x00sound"
    r, made = web("POST", "/api/songs", body)
    assert (r.status, made["name"]) == (201, "My Song-karaoke")
    assert (web.root / made["name"] / "source.mp3").read_bytes() == b"\n\x00sound"
    assert finish(web)["stage"] == "Working"
    song = web("GET", "/api/songs/" + quote(made["name"]))[1]
    assert song["artist"] == "source.mp3" and not song["ready"]
    assert web("POST", "/api/songs", body)[1]["name"] == "My Song 2-karaoke"


@pytest.mark.parametrize(
    "about",
    [{"lyrics": "", "filename": "a.mp3"}, {"lyrics": "la", "filename": "a.exe"}, {"lyrics": "la"}, {"lyrics": "la", "youtube": "https://example.com/x"}],
)
def test_bad_new_songs_leave_nothing_behind(web, about):
    assert web("POST", "/api/songs", json.dumps(about).encode() + b"\nsound")[0].status == 400
    assert list(web.root.iterdir()) == []


def test_one_job_at_a_time_and_cancel(ready, monkeypatch):
    fake_job(monkeypatch, "import time;time.sleep(60)")
    path = "/api/songs/tune-karaoke"
    assert ready("POST", path + "/render")[0].status == 202
    assert ready("POST", path + "/render")[0].status == 409
    assert ready("PUT", path + "/lines", [[{"start": 1, "end": 2, "text": "x"}]])[0].status == 409
    ready("POST", "/api/cancel")
    assert finish(ready)["error"] == "Cancelled"


def test_video_is_stale_after_a_change(ready, monkeypatch):
    path, d = "/api/songs/tune-karaoke", ready.root / "tune-karaoke"
    fake_job(monkeypatch, "import sys,pathlib;pathlib.Path(sys.argv[2],'karaoke.mp4').write_bytes(b'v')")
    ready("POST", path + "/render")
    assert finish(ready)["error"] == ""
    assert (d / "karaoke.mp4").exists() and not ready("GET", path)[1]["stale"]
    assert ready("PUT", path, {"lead": 0.2})[1]["stale"]


def test_a_job_that_dies_says_so(ready, monkeypatch):
    fake_job(monkeypatch, "raise SystemExit(3)")
    ready("POST", "/api/songs/tune-karaoke/render")
    assert "job.log" in finish(ready)["error"]


def test_mix_follows_the_marks(ready):
    ready("PUT", "/api/songs/tune-karaoke/lines", [[{"start": 0.2, "end": 0.8, "text": "{One}"}], [{"start": 1.5, "end": 1.8, "text": "(two)"}]])
    plan = ready("GET", "/api/songs/tune-karaoke/mix?backing=0")[1]
    assert {k: len(v) for k, v in plan.items()} == {"toLead": 100, "toBacking": 100, "gaps": 100}
    assert (plan["toLead"][25], plan["toBacking"][25], plan["toLead"][82], plan["toBacking"][82]) == (1, 0, 0, 1)


def test_preview_tracks_are_half_volume(ready):
    data, rate = sf.read(ready.root / "tune-karaoke" / "preview" / "lead.wav")
    assert rate == separation.RATE and data.std() == pytest.approx(0.05 * job.PREVIEW_SCALE, rel=0.05)
