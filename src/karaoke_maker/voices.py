"""Decides which voices are the lead, using the lyrics on top of what the separation model found.

Words the lyrics mark as lead take every voice heard during them out of the backing, and words marked as backing do the
opposite. During unmarked lines only the model's clear mistakes are put right (`leaderless`); between lines it is trusted.
"""

import numpy as np

from karaoke_maker.lyrics import Line
from karaoke_maker.separation import RATE, envelope, level

HOP = RATE // 50
# A mark reaches a little beyond its words, for breaths before and echoes after, but never into another word.
BEFORE_S, AFTER_S = 0.15, 0.6


def leaderless(lead: np.ndarray, backing: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Where the model found no lead although strong voices sing in the middle of the stereo picture; one value per frame.

    The models take a doubled lead for a group and file all of it under backing. Real backing is usually spread wide, or
    sung under a lead, and is left alone.
    """
    count = len(lead) // HOP
    if count < 2:
        return np.zeros(len(lead), np.float32)
    window = 75  # 1.5 s, so that the breaths of a lead do not look like its absence
    voices = level(backing, HOP, count, window)
    centre = level(backing.mean(axis=1, keepdims=True), HOP, count, window)
    sides = level((backing[:, :1] - backing[:, 1:]) / 2, HOP, count, window)
    alone = (level(lead, HOP, count, window) < voices - 12) & (sides < centre - 7) & (voices > level(band, HOP, count, window) - 15) & (voices > -40)
    return envelope(alone, HOP, len(lead), 50, 50)


def marked(lines: list[Line], voice: str, length: int) -> np.ndarray:
    """Where words with this mark ("lead", "backing" or "" for none) are sung; one value per frame."""
    flag = np.zeros(max(2, length // HOP), bool)
    words = sorted((w for line in lines for w in line.words), key=lambda w: w.start)
    together = {id(a): b for line in lines for a, b in zip(line.words, line.words[1:]) if a.voice == b.voice}
    for i, w in enumerate(words):
        if w.voice != voice:
            continue
        before = max((v.end for v in words[max(0, i - 8) : i] if v.voice != voice), default=0.0)
        following = next((v.start for v in words[i + 1 :] if v.voice != voice), float("inf"))
        start = min(w.start, max(w.start - BEFORE_S, before))
        end = max(w.end, min(w.end + AFTER_S, following))
        if id(w) in together:  # no hole between the words of a line
            end = max(end, together[id(w)].start)
        flag[int(start / HOP * RATE) : int(np.ceil(end / HOP * RATE))] = True
    return envelope(flag, HOP, length, 0, 0)


def moves(stems: dict[str, np.ndarray], lines: list[Line]) -> tuple[np.ndarray, np.ndarray]:
    """How much of the backing goes to the lead, and of the lead to the backing (0-1, one value per frame)."""
    lead, backing = stems["lead_vocals"], stems["backing_vocals"]
    to_lead, to_backing = marked(lines, "lead", len(lead)), marked(lines, "backing", len(lead))
    # Where a lead and a backing line overlap, the model's own split is the best there is.
    to_lead, to_backing = to_lead * (1 - to_backing), to_backing * (1 - to_lead)
    found = leaderless(lead, backing, stems["drums"] + stems["bass"] + stems["other"])
    unmarked = marked(lines, "", len(lead)) * (1 - to_backing)
    return np.maximum(to_lead, found * unmarked), to_backing


def assign(stems: dict[str, np.ndarray], lines: list[Line]) -> dict[str, np.ndarray]:
    to_lead, to_backing = (m[:, None] for m in moves(stems, lines))
    lead, backing = stems["lead_vocals"], stems["backing_vocals"]
    return {
        **stems,
        "lead_vocals": lead * (1 - to_backing) + backing * to_lead,
        "backing_vocals": backing * (1 - to_lead) + lead * to_backing,
    }
