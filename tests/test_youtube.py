import json

import pytest

from karaoke_maker import youtube


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=abcdefghi-_&list=PL1&t=4",
        "https://youtu.be/abcdefghi-_?si=x",
        "https://music.youtube.com/watch?v=abcdefghi-_",
        "https://m.youtube.com/shorts/abcdefghi-_",
    ],
)
def test_video_id(url):
    assert youtube.video_id(url) == "abcdefghi-_"


@pytest.mark.parametrize("url", ["https://example.com/watch?v=abcdefghijk", "https://youtube.com/@someone", "https://youtu.be/", "https://youtu.be/../../etc"])
def test_other_addresses_are_refused(url):
    with pytest.raises(ValueError, match="Not the address"):
        youtube.video_id(url)


def test_a_file_is_not_a_url():
    assert not youtube.is_url("songs/https.mp3")


def test_a_video_already_fetched_is_not_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.setattr(youtube, "CACHE", tmp_path)
    folder = tmp_path / "youtube" / "abcdefghijk"
    folder.mkdir(parents=True)
    (folder / "audio.webm").write_bytes(b"x")
    (folder / "about.json").write_text(json.dumps({"file": "audio.webm", "title": "T", "artist": "A"}))
    assert youtube.fetch("https://youtu.be/abcdefghijk") == youtube.Song(folder / "audio.webm", "T", "A")


def test_folder_name():
    assert youtube.folder_name("AC/DC: Live?") == "AC DC Live"
    assert youtube.folder_name("../..") == "song"
