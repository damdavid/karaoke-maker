"""Timed lyrics, plain-text clean-up, and LRC / Enhanced LRC (`<mm:ss.xx>` word tags) reading and writing."""

import re
from dataclasses import dataclass, field

_LINE_TAG = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
_WORD_TAG = re.compile(r"<(\d+):(\d+(?:\.\d+)?)>")
# "Fall , fall": left alone, the comma would be timed as a word of its own.
_LOOSE_PUNCTUATION = re.compile(r"\s+([,.;:!?…]+)(?=\s|$)")
BRACES = str.maketrans("", "", "{}")
_SECTION_TAG = re.compile(r"\[[^\]]*\]")
# Applied to an LRC's last line, which has no following line to end it.
LAST_LINE_S = 4.0
# A line-timed LRC says when a line starts, not when it stops, so its highlight is not stretched over a long break.
MAX_PLAIN_LINE_S = 6.0
# No sung word lasts longer than this; a longer one is a bad time.
MAX_WORD_S = 20.0


@dataclass
class Word:
    start: float
    end: float
    text: str
    voice: str = ""  # "backing" inside (parentheses), "lead" inside {braces}, which win; else not marked

    @property
    def shown(self) -> str:
        return self.text.translate(BRACES)


@dataclass
class Line:
    words: list[Word] = field(default_factory=list)

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return max(w.end for w in self.words)


def clean(text: str) -> str:
    """The sung text only: section tags such as [Chorus] and blank lines are removed."""
    lines = (" ".join(_SECTION_TAG.sub(" ", raw).split()) for raw in text.splitlines())
    return "\n".join(_LOOSE_PUNCTUATION.sub(r"\1", line) for line in lines if line)


def is_lrc(text: str) -> bool:
    return any(_LINE_TAG.match(raw.strip()) for raw in text.splitlines())


def tidy(lines: list[Line], duration: float | None = None) -> list[Line]:
    """Drops empty lines, puts every time in order and inside the song, and notes which words are marked lead or backing."""
    out = [line for line in lines if line.words]
    for line in out:
        round_, curly = 0, 0  # an unclosed bracket never leaks into the next line
        previous = 0.0
        for i, w in enumerate(line.words):
            w.start = max(w.start, previous)
            if duration is not None:
                w.start = min(w.start, duration)
            if w.end - w.start > MAX_WORD_S:
                following = line.words[i + 1].start if i + 1 < len(line.words) else 0.0
                w.end = following if w.start < following < w.start + MAX_WORD_S else w.start + 0.5
            w.end = max(w.end, w.start)
            if duration is not None:
                w.end = min(w.end, duration)
            previous = w.start
            round_ += w.text.count("(")
            curly += w.text.count("{")
            w.voice = "lead" if curly else "backing" if round_ else ""
            round_ = max(0, round_ - w.text.count(")"))
            curly = max(0, curly - w.text.count("}"))
    return sorted(out, key=lambda line: line.start)


def _secs(minutes: str, seconds: str) -> float:
    return int(minutes) * 60 + float(seconds)


def _spread(text: str, start: float, end: float) -> list[Word]:
    """Words of a line that only has a start time, sharing its span by length."""
    parts = text.split()
    total = sum(len(p) + 1 for p in parts)
    words, t = [], start
    for p in parts:
        step = (end - start) * (len(p) + 1) / total
        words.append(Word(t, t + step, p))
        t += step
    return words


def _tagged(body: str, end: float) -> list[Word]:
    tags = list(_WORD_TAG.finditer(body))
    words = []
    for i, tag in enumerate(tags):
        after = tags[i + 1] if i + 1 < len(tags) else None
        text = body[tag.end() : after.start() if after else len(body)].strip()
        if text:  # an empty one is the tag that ends the word before it
            start = _secs(*tag.groups())
            words.append(Word(start, _secs(*after.groups()) if after else max(start, end), text))
    return words


def parse_lrc(text: str) -> list[Line]:
    entries: list[tuple[float, str]] = []
    for raw in text.splitlines():
        raw = raw.strip()
        times, pos = [], 0
        while tag := _LINE_TAG.match(raw, pos):
            times.append(_secs(*tag.groups()))
            pos = tag.end()
        entries += [(t, raw[pos:].strip()) for t in times]
    entries.sort(key=lambda e: e[0])
    lines = []
    for i, (start, body) in enumerate(entries):
        end = entries[i + 1][0] if i + 1 < len(entries) else start + LAST_LINE_S
        if _WORD_TAG.search(body):
            lines.append(Line(_tagged(body, end)))
        else:
            lines.append(Line(_spread(body, start, min(end, start + MAX_PLAIN_LINE_S))))
    return tidy(lines)


def _stamp(t: float) -> str:
    cs = round(max(t, 0) * 100)
    return f"{cs // 6000:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def to_lrc(lines: list[Line]) -> str:
    """Enhanced LRC. A word's own end is written only when it is not simply where the next word starts."""
    out = []
    for line in lines:
        parts = []
        for i, w in enumerate(line.words):
            parts.append(f"<{_stamp(w.start)}>{w.text}")
            following = line.words[i + 1].start if i + 1 < len(line.words) else None
            if following is None or _stamp(following) != _stamp(w.end):
                if following is None or w.end < following:
                    parts.append(f"<{_stamp(w.end)}>")
        out.append(f"[{_stamp(line.start)}]" + " ".join(parts))
    return "\n".join(out) + "\n"
