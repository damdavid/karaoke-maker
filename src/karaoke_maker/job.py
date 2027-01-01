"""One slow job for the web page, run as its own process so that it can be cancelled and gives its memory back.

`python -m karaoke_maker.job prepare|preview|render FOLDER`, with the song's settings as JSON on standard input. It reports on
standard output, one JSON object per line after MARK; anything else printed there comes from a library.
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from karaoke_maker import lyrics as lyr
from karaoke_maker import pipeline, separation, youtube

MARK = "@@karaoke "
# What the page mixes live. Written at half volume, as a single stem can be louder than a 16-bit file can hold.
PREVIEW = {"band": ("drums", "bass", "other"), "backing": ("backing_vocals",), "lead": ("lead_vocals",)}
PREVIEW_SCALE = 0.5


def tell(**event) -> None:
    print(MARK + json.dumps(event), flush=True)


def write_preview(stems: dict[str, np.ndarray], out: Path) -> None:
    folder = out / "preview"
    folder.mkdir(exist_ok=True)
    for name, parts in PREVIEW.items():
        tmp = folder / f".{name}.tmp.wav"  # cancelling must not leave half a file under the real name
        sf.write(tmp, sum(stems[p] for p in parts) * PREVIEW_SCALE, separation.RATE, subtype="PCM_16")
        tmp.replace(folder / f"{name}.wav")


def main(kind: str, out: Path, song: dict) -> None:
    def say(message: str) -> None:
        tell(stage=message)

    if song["youtube"]:
        say("Getting the sound from YouTube")
        found = youtube.fetch(song["youtube"])
        audio = found.path
        names = {k: v for k, v in (("title", found.title), ("artist", found.artist)) if not song[k]}
        if names:
            tell(set=names)
    else:
        audio = out / song["audio"]  # an absolute path stays as it is
    say("Separating lead vocal, backing vocals and instruments" if kind == "prepare" else "Getting the separated tracks ready")
    stems = separation.get_stems(audio, out / "stems", song["model"])
    if kind != "render":
        write_preview(stems, out)
    if kind == "preview":
        return
    if kind == "prepare":
        lines = pipeline.time_lyrics(stems, out, song["lyrics"], say, song["language"], fast=song["fast"])
        if not lines:
            raise ValueError("There are no words in the lyrics")
        if lyr.is_lrc(song["lyrics"]):
            pipeline.save_lrc(out, lines, say)
        return
    lines = lyr.tidy(lyr.parse_lrc((out / "lyrics.lrc").read_text(encoding="utf-8")), len(stems["drums"]) / separation.RATE)
    if not lines:
        raise ValueError("There are no words in the lyrics")
    say("Drawing the video")
    pipeline.make_video(
        stems,
        lines,
        out,
        title=song["title"],
        artist=song["artist"],
        background=out / song["background"] if song["background"] else None,
        size=song["size"],
        backing=song["backing"],
        lead=song["lead"],
        guide=song["guide"],
        on_progress=lambda fraction: tell(progress=round(fraction, 3)),
    )


if __name__ == "__main__":
    try:
        main(sys.argv[1], Path(sys.argv[2]), json.load(sys.stdin))
    except (ValueError, RuntimeError, OSError) as error:
        tell(error=str(error))
        sys.exit(1)
