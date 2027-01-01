"""Finds when each word of known lyrics is sung (stable-ts / Whisper). Adapted from music-video-maker."""

import copy
from pathlib import Path

from karaoke_maker.lyrics import BRACES, MAX_WORD_S, Line, Word, tidy

# Refining nudges a word to where it is heard; a bigger move than this means it went wrong.
MAX_REFINED_SHIFT_S = 1.5


def _keep_sane(refined, before) -> None:
    """Takes only believable new starts from refining, which clips held notes, so words keep their aligned ends."""
    old = [w for seg in before.segments for w in seg.words]
    new = [w for seg in refined.segments for w in seg.words]
    if len(old) != len(new):
        return
    for was, now in zip(old, new):
        if now.start < 0 or now.end < now.start or now.end - now.start > MAX_WORD_S or abs(now.start - was.start) > MAX_REFINED_SHIFT_S:
            now.start = was.start
    for i, (was, now) in enumerate(zip(old, new)):
        following = new[i + 1].start if i + 1 < len(new) else was.end
        now.end = max(now.start, min(was.end, following))


def restore_marks(segments: list[list[Word]], text: str) -> None:
    """Puts back the {braces} that were taken out so that Whisper would not stumble over them."""
    given = text.splitlines()
    if len(given) != len(segments):
        return
    for words, line in zip(segments, given):
        parts = line.split()
        if "{" not in line or not words:
            continue
        if len(parts) == len(words):
            for w, part in zip(words, parts):
                w.text = part
        elif line.startswith("{") and line.endswith("}"):
            words[0].text, words[-1].text = "{" + words[0].text, words[-1].text + "}"


def align(vocals: Path, text: str, duration: float, language: str = "en", model: str = "medium", refine: bool = True) -> list[Line]:
    """`text` is one lyric line per line; the line breaks are kept."""
    import stable_whisper  # slow imports
    from whisper.audio import load_audio

    # CPU: Whisper's MPS path is unreliable with stable-ts' alignment.
    whisper = stable_whisper.load_model(model, device="cpu")
    # Given a path, stable-ts streams it and stops at the last word, which makes ffmpeg print "Broken pipe" errors.
    sound = load_audio(str(vocals))
    result = whisper.align(sound, text.translate(BRACES), language=language, original_split=True)
    if result is None or not any(seg.words for seg in result.segments):
        raise ValueError("Could not match the lyrics to the vocals. Are they the lyrics of this song?")
    if refine:
        before = copy.deepcopy(result)
        whisper.refine(sound, result)
        _keep_sane(result, before)
    segments = [[Word(w.start, w.end, w.word.strip()) for w in seg.words if w.word.strip()] for seg in result.segments]
    restore_marks(segments, text)
    return tidy([Line(words) for words in segments], duration)
