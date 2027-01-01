"""The web page: a small local server over a folder of songs, using only the standard library.

Each song is a folder `<name>-karaoke` holding `song.json` (its settings) and the same files the command line makes. It only
listens on this computer, and refuses requests made by other web pages (see `Handler._allowed`).
"""

import argparse
import hashlib
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import soundfile as sf

from karaoke_maker import lyrics as lyr
from karaoke_maker import separation, voices, youtube
from karaoke_maker.job import MARK, PREVIEW, PREVIEW_SCALE
from karaoke_maker.render import SIZES

DEFAULTS = {
    "title": "",
    "artist": "",
    "lyrics": "",
    "youtube": "",
    "audio": "",
    "background": "",
    "language": "en",
    "model": "bs",
    "size": "1080p",
    "fast": False,
    "backing": 1.0,
    "lead": 0.0,
    "guide": 0.3,
    "made": "",  # fingerprint of what the finished video was made from
}
PAGE = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
DOWNLOADS = {"karaoke.mp4", "karaoke.wav", "lyrics.lrc"}
AUDIO_TYPES = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".aif", ".aiff", ".wma", ".mp4"}
PICTURE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
MAX_JSON, MAX_UPLOAD = 2_000_000, 2_000_000_000


class Problem(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def check_settings(given: dict) -> dict:
    """The settings a page may change, checked; anything else is refused."""
    out = {}
    for key, value in given.items():
        if key in ("backing", "lead", "guide"):
            ok = isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 2
        elif key == "fast":
            ok = isinstance(value, bool)
        elif key == "model":
            ok = value in separation.KARAOKE_MODELS
        elif key == "size":
            ok = value in SIZES
        elif key == "language":
            ok = isinstance(value, str) and re.fullmatch(r"[a-z]{2,3}", value) is not None
        else:
            ok = key in ("title", "artist", "lyrics") and isinstance(value, str)
        if not ok:
            raise Problem(400, f"Not a valid value for {key}")
        out[key] = value.strip() if key in ("title", "artist") else value
    return out


class Library:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.job: dict | None = None  # the running job, or the last one
        self.process: subprocess.Popen | None = None

    def names(self) -> list[str]:
        for d in self.root.glob("*-karaoke"):
            if not (d / "song.json").exists() and (d / "stems" / "stems.json").exists() and (d / "lyrics.lrc").exists():
                self._adopt(d)
        return sorted((d.name for d in self.root.iterdir() if (d / "song.json").is_file()), key=str.lower)

    def _adopt(self, d: Path) -> None:
        """Lists a song that was made on the command line, if the file it came from is still beside its folder."""
        stem = d.name.removesuffix("-karaoke")
        source = next((p for p in sorted(self.root.iterdir()) if p.stem == stem and p.suffix.lower() in AUDIO_TYPES), None)
        if source:
            lines = lyr.parse_lrc((d / "lyrics.lrc").read_text(encoding="utf-8"))
            words = "\n".join(" ".join(w.text for w in line.words) for line in lines)
            self._write(d, {**DEFAULTS, "title": stem, "audio": str(source), "lyrics": words})

    def folder(self, name: str) -> Path:
        if name not in self.names():
            raise Problem(404, "No such song")
        return self.root / name

    def read(self, d: Path) -> dict:
        return {**DEFAULTS, **json.loads((d / "song.json").read_text(encoding="utf-8"))}

    def _write(self, d: Path, song: dict) -> None:
        tmp = d / ".song.json.tmp"
        tmp.write_text(json.dumps(song, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(d / "song.json")

    def change(self, d: Path, changes: dict) -> None:
        with self.lock:
            self._write(d, {**self.read(d), **changes})

    def create(self, about: dict, body, length: int) -> str:
        """A new song, from a YouTube address or from `length` bytes of sound in `body`."""
        address, filename = str(about.pop("youtube", "")).strip(), Path(str(about.pop("filename", ""))).name
        song = {**DEFAULTS, **check_settings(about)}
        if not lyr.is_lrc(song["lyrics"]) and not lyr.clean(song["lyrics"]):
            raise Problem(400, "Paste the lyrics first")
        suffix = Path(filename).suffix.lower()
        if address:
            try:
                video = youtube.video_id(address)
            except ValueError as error:
                raise Problem(400, str(error)) from error
            song["youtube"] = f"https://www.youtube.com/watch?v={video}"
        elif suffix not in AUDIO_TYPES or length <= 0:
            raise Problem(400, "Choose a sound file, such as an MP3, or paste a YouTube address")
        base = youtube.folder_name(song["title"] or Path(filename).stem or song["youtube"][-11:])
        if not address:
            song["title"] = song["title"] or Path(filename).stem
        with self.lock:
            n, name = 1, f"{base}-karaoke"
            while (self.root / name).exists():
                n += 1
                name = f"{base} {n}-karaoke"
            d = self.root / name
            d.mkdir()
        try:
            if not address:
                song["audio"] = f"source{suffix}"
                _save(body, length, d / song["audio"])
            self._write(d, song)
        except BaseException:
            shutil.rmtree(d)  # only ever the folder made just above
            raise
        return name

    def fingerprint(self, d: Path, song: dict) -> str:
        used = [song[k] for k in ("title", "artist", "size", "backing", "lead", "guide", "model", "background")]
        lrc = d / "lyrics.lrc"
        return hashlib.sha256(json.dumps([used, lrc.read_text(encoding="utf-8") if lrc.exists() else ""]).encode()).hexdigest()

    def describe(self, name: str) -> dict:
        d = self.folder(name)
        song = self.read(d)
        lrc, video = d / "lyrics.lrc", d / "karaoke.mp4"
        lines = lyr.parse_lrc(lrc.read_text(encoding="utf-8")) if lrc.exists() else []
        ready = bool(lines) and (d / "stems" / "stems.json").exists()
        return {
            **{k: v for k, v in song.items() if k not in ("audio", "made")},
            "name": name,
            "ready": ready,
            "preview": ready and separation.up_to_date(d / "stems") and all((d / "preview" / f"{p}.wav").exists() for p in PREVIEW),
            "previewScale": PREVIEW_SCALE,
            "lines": [[{"start": w.start, "end": w.end, "text": w.text} for w in line.words] for line in lines],
            "video": video.stat().st_mtime_ns if video.exists() else None,
            "stale": video.exists() and bool(song["made"]) and song["made"] != self.fingerprint(d, song),
        }

    def save_lines(self, d: Path, given) -> None:
        try:
            lines = [
                lyr.Line([lyr.Word(float(w["start"]), float(w["end"]), re.sub(r"[<>\[\]]", "", " ".join(str(w["text"]).split()))) for w in line])
                for line in given
            ]
        except (TypeError, KeyError, ValueError) as error:
            raise Problem(400, "Those are not timed lyrics") from error
        for line in lines:
            line.words = [w for w in line.words if w.text and 0 <= w.start < 36000 and w.end < 36000]
        lines = lyr.tidy(lines)
        if not lines:
            raise Problem(400, "At least one line is needed")
        tmp = d / ".lyrics.lrc.tmp"
        tmp.write_text(lyr.to_lrc(lines), encoding="utf-8")
        tmp.replace(d / "lyrics.lrc")

    def mix(self, d: Path, backing: float) -> dict[str, list[float]]:
        """What the page needs to mix as the video will be, 50 times a second: how much backing counts as lead, how much
        lead counts as backing, and how much of the guide is heard with this much backing."""
        sound = {}
        for p in PREVIEW:
            path = d / "preview" / f"{p}.wav"
            if not path.exists():
                raise Problem(409, "The song is not ready yet")
            sound[p] = sf.read(path, dtype="float32", always_2d=True)[0] / PREVIEW_SCALE
        silent = np.zeros_like(sound["band"])
        stems = {"drums": sound["band"], "bass": silent, "other": silent, "lead_vocals": sound["lead"], "backing_vocals": sound["backing"]}
        lines = lyr.parse_lrc((d / "lyrics.lrc").read_text(encoding="utf-8"))
        to_lead, to_backing = voices.moves(stems, lines)
        stems = voices.assign(stems, lines)
        gaps = separation.gap_guide(sound["band"] + backing * stems["backing_vocals"], stems["lead_vocals"])
        hop = separation.RATE // 50
        every = slice(hop // 2, None, hop)
        return {k: np.round(v[every].astype(float), 3).tolist() for k, v in (("toLead", to_lead), ("toBacking", to_backing), ("gaps", gaps))}

    def busy(self, name: str | None = None) -> bool:
        return bool(self.job and self.job["running"] and name in (None, self.job["name"]))

    def start(self, name: str, kind: str) -> None:
        d = self.folder(name)
        with self.lock:
            if self.busy():
                raise Problem(409, f"Still working on {self.job['name'].removesuffix('-karaoke')}. Wait for it, or cancel it.")
            song = self.read(d)
            if kind == "render" and not (d / "lyrics.lrc").exists():
                raise Problem(409, "The song is not ready yet")
            if kind == "prepare" and not lyr.is_lrc(song["lyrics"]) and not lyr.clean(song["lyrics"]):
                raise Problem(400, "Paste the lyrics first")
            made = self.fingerprint(d, song)
            job = {"name": name, "kind": kind, "running": True, "stage": "Starting", "progress": None, "error": "", "began": time.time()}
            with open(d / "job.log", "wb") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", "karaoke_maker.job", kind, str(d)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    start_new_session=True,  # so that cancelling also stops its ffmpeg
                )
            self.job, self.process = job, process
        try:
            process.stdin.write(json.dumps(song))
            process.stdin.close()
        except BrokenPipeError:
            pass  # it has already failed; _watch says so
        threading.Thread(target=self._watch, args=(d, job, process, made), daemon=True).start()

    def _watch(self, d: Path, job: dict, process: subprocess.Popen, made: str) -> None:
        for raw in process.stdout:
            if not raw.startswith(MARK):
                continue
            event = json.loads(raw[len(MARK) :])
            if "set" in event:
                self.change(d, event["set"])
            if "stage" in event:
                job["progress"] = None
            job.update({k: v for k, v in event.items() if k in ("stage", "progress", "error")})
        code = process.wait()
        if code == 0 and job["kind"] == "render":
            self.change(d, {"made": made})
        elif code and not job["error"]:
            job["error"] = f"It stopped unexpectedly. Details are in {d / 'job.log'}"
        job["running"] = False

    def cancel(self) -> None:
        with self.lock:
            if not self.busy():
                return
            self.job["error"] = "Cancelled"
            try:
                if hasattr(os, "killpg"):
                    os.killpg(self.process.pid, signal.SIGKILL)
                else:
                    self.process.kill()
            except ProcessLookupError:
                pass


def _save(body, length: int, path: Path) -> None:
    with open(path, "wb") as f:
        while length:
            piece = body.read(min(length, 1 << 20))
            if not piece:
                raise Problem(400, "The upload was cut short")
            f.write(piece)
            length -= len(piece)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    library: Library

    def log_message(self, *args) -> None:
        pass

    def _allowed(self) -> bool:
        """Only this page may use the server.

        The Host check stops another site from reaching it through a name that points at this computer, and a custom header
        cannot be sent from another site without a permission this server never gives.
        """
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost") and (self.command in ("GET", "HEAD") or self.headers.get("X-Karaoke") == "1")

    def _send(self, status: int, data: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, value, status: int = 200) -> None:
        self._send(status, json.dumps(value).encode(), "application/json")

    def _body(self) -> dict | list:
        if self.length > MAX_JSON:
            raise Problem(413, "That is too much text")
        raw = self.rfile.read(self.length)
        self.length = 0
        try:
            return json.loads(raw or b"{}")
        except ValueError as error:
            raise Problem(400, "That is not JSON") from error

    def _file(self, path: Path, download: str = "") -> None:
        """Sends a file, or the part of it asked for (players need that to seek)."""
        if not path.is_file():
            raise Problem(404, "No such file")
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            first, last, status = 0, size - 1, 200
            asked = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            if asked and any(asked.groups()):
                a, b = asked.groups()
                first = int(a) if a else max(0, size - int(b))
                last = min(int(b), size - 1) if a and b else size - 1
                if first > last:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(last - first + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if status == 206:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            if download:
                plain = re.sub(r'[^\x20-\x7e]|["\\]', "_", download)
                self.send_header("Content-Disposition", f'attachment; filename="{plain}"')
            self.end_headers()
            if self.command == "HEAD":
                return
            f.seek(first)
            left = last - first + 1
            while left and (piece := f.read(min(left, 1 << 20))):
                self.wfile.write(piece)
                left -= len(piece)

    def _handle(self) -> None:
        try:
            self.length = max(0, int(self.headers.get("Content-Length") or 0))
        except ValueError:
            self.length = 0
        try:
            if not self._allowed():
                raise Problem(403, "Not allowed")
            if self.length > MAX_UPLOAD:
                raise Problem(413, "That file is too big")
            self._route()
        except Problem as problem:
            self._json({"error": str(problem)}, problem.status)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the browser stopped listening, as players do when seeking
        if self.length:  # an unread body would be taken for the next request
            self.close_connection = True

    do_GET = do_HEAD = do_POST = do_PUT = _handle

    def _route(self) -> None:
        url, library = urlsplit(self.path), self.library
        query = parse_qs(url.query, keep_blank_values=True)
        verb = "GET" if self.command == "HEAD" else self.command
        if verb == "GET" and url.path in PAGE:
            name = PAGE[url.path]
            kind = {"html": "text/html", "js": "text/javascript", "css": "text/css"}[name.rsplit(".", 1)[1]]
            return self._send(200, files("karaoke_maker").joinpath("web", name).read_bytes(), f"{kind}; charset=utf-8")
        parts = [unquote(p) for p in url.path.strip("/").split("/")]
        match (verb, *parts):
            case ("GET", "api", "songs"):
                return self._json({"songs": library.names(), "job": library.job, "now": time.time()})
            case ("GET", "api", "job"):
                return self._json({"job": library.job, "now": time.time()})
            case ("POST", "api", "songs"):
                # One line of JSON, then the sound file itself.
                head = self.rfile.readline(min(self.length, MAX_JSON))
                self.length -= len(head)
                try:
                    about = json.loads(head)
                    assert isinstance(about, dict)
                except (ValueError, AssertionError) as error:
                    raise Problem(400, "That is not a song") from error
                length, self.length = self.length, 0
                try:
                    name = library.create(about, self.rfile, length)
                except Problem:
                    self.length = length  # not read, or not all of it
                    raise
                if not library.busy():
                    library.start(name, "prepare")
                return self._json({"name": name}, 201)
            case ("GET", "api", "songs", name):
                return self._json(library.describe(name))
            case ("GET", "api", "songs", name, "mix"):
                try:
                    backing = min(2.0, max(0.0, float(query.get("backing", ["1"])[0])))
                except ValueError as error:
                    raise Problem(400, "Not a volume") from error
                return self._json(library.mix(library.folder(name), backing))
            case ("GET", "api", "songs", name, "sound", part) if part in PREVIEW:
                return self._file(library.folder(name) / "preview" / f"{part}.wav")
            case ("GET", "api", "songs", name, "files", file) if file in DOWNLOADS:
                title = name.removesuffix("-karaoke")
                return self._file(library.folder(name) / file, f"{title} (karaoke){Path(file).suffix}" if "download" in query else "")
            case ("PUT", "api", "songs", name):
                d, given = library.folder(name), self._body()
                if not isinstance(given, dict):
                    raise Problem(400, "Those are not settings")
                library.change(d, check_settings(given))
                return self._json(library.describe(name))
            case ("PUT", "api", "songs", name, "lines"):
                d, given = library.folder(name), self._body()
                if library.busy(name):
                    raise Problem(409, "Wait until the current step is done")
                library.save_lines(d, given)
                return self._json(library.describe(name))
            case ("PUT", "api", "songs", name, "background"):
                d, suffix = library.folder(name), Path(query.get("filename", [""])[0]).suffix.lower()
                if not self.length:
                    library.change(d, {"background": ""})
                    return self._json(library.describe(name))
                if suffix not in PICTURE_TYPES:
                    raise Problem(400, "Choose a JPG, PNG or WebP picture")
                file, length = f"background-{time.time_ns()}{suffix}", self.length
                self.length = 0
                _save(self.rfile, length, d / file)
                library.change(d, {"background": file})
                return self._json(library.describe(name))
            case ("POST", "api", "songs", name, ("prepare" | "preview" | "render") as kind):
                self._body()
                library.start(name, kind)
                return self._json({"job": library.job, "now": time.time()}, 202)
            case ("POST", "api", "cancel"):
                self._body()
                library.cancel()
                return self._json({})
        raise Problem(404, "No such page")


def make_server(root: Path, port: int) -> ThreadingHTTPServer:
    handler = type("SongHandler", (Handler,), {"library": Library(root)})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="karaoke-maker --web", description="Make karaoke videos on a web page that runs on this computer.")
    p.add_argument("--songs", type=Path, default=Path("songs"), help="folder the songs are kept in (default: songs, here)")
    p.add_argument("--port", type=int, default=8040)
    p.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = p.parse_args(argv)
    if not shutil.which("ffmpeg"):
        sys.exit("karaoke-maker: ffmpeg is not installed (macOS: brew install ffmpeg)")
    try:
        server = make_server(args.songs, args.port)
    except OSError as error:
        sys.exit(f"karaoke-maker: cannot use port {args.port} ({error.strerror}). Is it already running? Try --port {args.port + 1}")
    address = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Karaoke maker is at {address} (songs in {args.songs.resolve()}). Press Ctrl+C to stop.", flush=True)
    if not args.no_open:
        webbrowser.open(address)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")
    finally:
        server.RequestHandlerClass.library.cancel()
        server.server_close()
