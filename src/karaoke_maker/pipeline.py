"""The steps from a song to its karaoke video, shared by the command line and the web page."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf

from karaoke_maker import lyrics as lyr
from karaoke_maker import separation, voices
from karaoke_maker.render import SIZES, Scene, render

Say = Callable[[str], None]


def save_lrc(out: Path, lines: list[lyr.Line], say: Say) -> None:
    lrc, text = out / "lyrics.lrc", lyr.to_lrc(lines)
    if lrc.exists() and lrc.read_text(encoding="utf-8") != text:
        n = 1
        while (backup := out / f"lyrics.{n}.lrc").exists():
            n += 1
        lrc.replace(backup)  # it may hold hand-made corrections
        say(f"Kept the earlier timing as {backup.name}")
    lrc.write_text(text, encoding="utf-8")


def time_lyrics(
    stems: dict[str, np.ndarray], out: Path, text: str, say: Say, language: str = "en", whisper_model: str = "medium", fast: bool = False
) -> list[lyr.Line]:
    """The lyrics with their times: read from `text` if it is an LRC, else found by listening."""
    duration = len(stems["drums"]) / separation.RATE
    if lyr.is_lrc(text):
        return lyr.tidy(lyr.parse_lrc(text), duration)
    from karaoke_maker.alignment import align

    say("Timing the lyrics" + ("" if fast else " (a slow step; the fast setting skips its fine-tuning)"))
    # Backing vocals are included, so that (echoed words) in the lyrics have something to match.
    vocals = out / "stems" / "all_vocals.wav"
    sf.write(vocals, stems["lead_vocals"] + stems["backing_vocals"], separation.RATE, subtype="FLOAT")
    lines = align(vocals, lyr.clean(text), duration, language, whisper_model, not fast)
    save_lrc(out, lines, say)
    return lines


def make_video(
    stems: dict[str, np.ndarray],
    lines: list[lyr.Line],
    out: Path,
    *,
    title: str = "",
    artist: str = "",
    background: Path | None = None,
    font: Path | None = None,
    size: str = "1080p",
    backing: float = 1.0,
    lead: float = 0.0,
    guide: float = 0.0,
    start: float = 0.0,
    seconds: float | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    duration = len(stems["drums"]) / separation.RATE
    stems = voices.assign(stems, lines)
    sound = out / "karaoke.wav"
    sf.write(sound, separation.karaoke_mix(stems, backing, lead, guide), separation.RATE, subtype="PCM_16")
    scene = Scene(lines, SIZES[size], title, artist, background, font)
    seconds = min(seconds or duration, duration - start)
    partial = start > 0 or seconds < duration - 0.01
    video = out / ("preview.mp4" if partial else "karaoke.mp4")
    render(scene, sound, video, start, seconds, on_progress=on_progress)
    return video
