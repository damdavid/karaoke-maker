import argparse
import shutil
import sys
import time
from pathlib import Path

from karaoke_maker import lyrics as lyr
from karaoke_maker import pipeline, separation, youtube
from karaoke_maker.render import SIZES


def _volume(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 2:
        raise argparse.ArgumentTypeError("must be between 0 and 2")
    return value


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="karaoke-maker", description="Make a karaoke MP4 from a song and its lyrics.", epilog="karaoke-maker --web opens the web page instead.")
    p.add_argument("audio", help="the song: an MP3 (or anything ffmpeg reads) or a YouTube address")
    p.add_argument("lyrics", type=Path, help="the words as plain text, or an .lrc file whose timing is used as it is")
    p.add_argument("-o", "--out", type=Path, help="output folder (default: '<song>-karaoke' next to the song, or here for YouTube)")
    p.add_argument("--title", default="", help="shown before the singing starts")
    p.add_argument("--artist", default="")
    p.add_argument("--background", type=Path, help="picture to put, blurred and darkened, behind the words")
    p.add_argument("--font", type=Path, help=".ttf/.otf file (needed for scripts Arial or DejaVu lack)")
    p.add_argument("--size", choices=SIZES, default="1080p")
    p.add_argument("--backing", type=_volume, default=1.0, metavar="VOLUME", help="backing vocals: 0 = none, 1 = as recorded (default)")
    p.add_argument("--lead", type=_volume, default=0.0, metavar="VOLUME", help="lead vocal: 0 = none (default); 0.15 makes a quiet guide")
    p.add_argument("--gap-guide", type=_volume, default=0.3, metavar="VOLUME", help="lead vocal only where the band stops playing (default: 0.3; 0 = none)")
    p.add_argument("--model", choices=separation.KARAOKE_MODELS, default="bs", help="which model takes the lead out (default: bs)")
    p.add_argument("--language", default="en", help="language code of the lyrics (default: en)")
    p.add_argument("--whisper-model", default="medium", help="Whisper model used for timing (default: medium)")
    p.add_argument("--fast", action="store_true", help="skip refining the word timing, the slowest step")
    p.add_argument("--start", type=float, default=0.0, metavar="SECONDS", help="make only part of the video, from here")
    p.add_argument("--duration", type=float, metavar="SECONDS", help="make only this much of the video")
    return p


def _progress(fraction: float) -> None:
    if sys.stderr.isatty():
        print(f"\r  {fraction:4.0%}", end="", file=sys.stderr, flush=True)


def run(args: argparse.Namespace) -> Path:
    from_youtube = youtube.is_url(args.audio)
    audio = None if from_youtube else Path(args.audio)
    for path in (audio, args.lyrics, args.background, args.font):
        if path and not path.is_file():
            raise ValueError(f"No such file: {path}")
    if not shutil.which("ffmpeg"):
        raise ValueError("ffmpeg is not installed (macOS: brew install ffmpeg)")
    text = args.lyrics.read_text(encoding="utf-8-sig")
    if not lyr.is_lrc(text) and not lyr.clean(text):
        raise ValueError(f"{args.lyrics} has no lyrics in it")
    began = time.monotonic()

    def say(message: str) -> None:
        print(f"[{time.monotonic() - began:4.0f}s] {message}", flush=True)

    title, artist = args.title, args.artist
    if from_youtube:
        say("Getting the sound from YouTube")
        song = youtube.fetch(args.audio)
        audio = song.path
        title, artist = title or song.title, artist or song.artist
        out = args.out or Path(f"{youtube.folder_name(song.title)}-karaoke")
    else:
        out = args.out or audio.with_name(f"{audio.stem}-karaoke")
    out.mkdir(parents=True, exist_ok=True)

    say("Separating lead vocal, backing vocals and instruments")
    stems = separation.get_stems(audio, out / "stems", args.model)
    duration = len(stems["drums"]) / separation.RATE
    if args.start < 0 or args.start >= duration or (args.duration is not None and args.duration <= 0):
        raise ValueError(f"--start and --duration must pick a part of the song, which is {duration:.0f} s long")
    lines = pipeline.time_lyrics(stems, out, text, say, args.language, args.whisper_model, args.fast)
    if not lines:
        raise ValueError(f"{args.lyrics} has no lyrics in it")

    say("Drawing the video")
    video = pipeline.make_video(
        stems,
        lines,
        out,
        title=title,
        artist=artist,
        background=args.background,
        font=args.font,
        size=args.size,
        backing=args.backing,
        lead=args.lead,
        guide=args.gap_guide,
        start=args.start,
        seconds=args.duration,
        on_progress=_progress,
    )
    if sys.stderr.isatty():
        print("\r", end="", file=sys.stderr)
    say(f"Done: {video}")
    return video


def main() -> None:
    if "--web" in sys.argv[1:]:
        from karaoke_maker import server

        return server.main([a for a in sys.argv[1:] if a != "--web"])
    try:
        run(parser().parse_args())
    except (ValueError, RuntimeError) as error:
        sys.exit(f"karaoke-maker: {error}")
    except KeyboardInterrupt:
        sys.exit("\nStopped")
