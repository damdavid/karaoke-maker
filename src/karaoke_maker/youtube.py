"""Gets the sound of a YouTube video, kept in the cache so that making the video again does not download it again."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from karaoke_maker.separation import CACHE

_ID = re.compile(r"[\w-]{11}")
_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}


@dataclass
class Song:
    path: Path
    title: str
    artist: str


def is_url(text: str) -> bool:
    return text.lower().startswith(("http://", "https://"))


def video_id(url: str) -> str:
    parts = urlsplit(url)
    host, path = (parts.hostname or "").lower(), parts.path.strip("/").split("/")
    found = ""
    if host == "youtu.be":
        found = path[0]
    elif host in _HOSTS:
        if path[0] == "watch":
            found = parse_qs(parts.query).get("v", [""])[0]
        elif path[0] in ("shorts", "live", "embed") and len(path) > 1:
            found = path[1]
    if not _ID.fullmatch(found):
        raise ValueError(f"Not the address of a YouTube video: {url}")
    return found


def fetch(url: str) -> Song:
    video = video_id(url)
    folder = CACHE / "youtube" / video
    about = folder / "about.json"
    if about.exists():
        known = json.loads(about.read_text(encoding="utf-8"))
        if (folder / known["file"]).exists():
            return Song(folder / known["file"], known["title"], known["artist"])

    from yt_dlp import YoutubeDL  # slow import
    from yt_dlp.utils import DownloadError

    folder.mkdir(parents=True, exist_ok=True)
    options = {
        "format": "bestaudio/best",
        "outtmpl": str(folder / "audio.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        # YouTube needs one of these installed; yt-dlp only looks for Deno unless told otherwise.
        "js_runtimes": {"deno": {}, "node": {}},
    }
    try:
        with YoutubeDL(options) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video}")
    except DownloadError as error:
        raise ValueError(f"Could not get the sound from YouTube. {error}") from error
    path = Path(info["requested_downloads"][0]["filepath"])
    song = Song(path, info.get("track") or info.get("title") or video, info.get("artist") or info.get("channel") or "")
    about.write_text(json.dumps({"file": path.name, "title": song.title, "artist": song.artist}), encoding="utf-8")
    return song


def folder_name(title: str) -> str:
    """The title as a safe folder name."""
    return re.sub(r'[\s<>:"/\\|?*\x00-\x1f]+', " ", title).strip(" .")[:100] or "song"
