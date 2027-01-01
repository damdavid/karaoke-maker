import numpy as np
import pytest

from karaoke_maker import voices
from karaoke_maker.lyrics import parse_lrc
from karaoke_maker.separation import RATE


def stems(seconds=12, lead_until=None):
    rng = np.random.default_rng(3)
    one, two = (rng.normal(0, 0.1, (seconds * RATE, 1)).astype(np.float32) for _ in range(2))
    zero = np.zeros((seconds * RATE, 2), np.float32)
    lead = np.hstack([one, one])
    if lead_until is not None:
        lead[lead_until * RATE :] = 0
    return {"lead_vocals": lead, "backing_vocals": np.hstack([two, two]), "drums": np.hstack([two, one]), "bass": zero, "other": zero}


def at(x, t):
    return x[int(t * RATE)]


def test_marks_move_every_voice():
    s = stems()
    out = voices.assign(s, parse_lrc("[00:02.00]<00:02.00>{lead <00:03.00>line} <00:04.00>\n[00:07.00]<00:07.00>(woo <00:08.00>"))
    both = s["lead_vocals"] + s["backing_vocals"]
    np.testing.assert_allclose(at(out["lead_vocals"], 3), at(both, 3), atol=1e-6)
    assert np.abs(at(out["backing_vocals"], 3)).max() < 1e-6
    np.testing.assert_allclose(at(out["backing_vocals"], 7.5), at(both, 7.5), atol=1e-6)
    np.testing.assert_array_equal(at(out["lead_vocals"], 10), at(s["lead_vocals"], 10))  # nothing is sung there
    np.testing.assert_allclose(out["lead_vocals"] + out["backing_vocals"], both, atol=1e-6)


def test_a_mark_does_not_reach_into_other_words():
    lines = parse_lrc("[00:02.00]<00:02.00>{lead} <00:03.00>(back) <00:04.00>")
    lead, backing = voices.marked(lines, "lead", 6 * RATE), voices.marked(lines, "backing", 6 * RATE)
    assert at(lead, 2.8) == pytest.approx(1) and at(lead, 3.2) == 0
    assert at(backing, 2.8) == 0 and at(backing, 4.4) == pytest.approx(1)


def test_unmarked_lines_mend_a_missing_lead_but_other_places_are_left_alone():
    s = stems(lead_until=0)  # strong, centred voices and no lead at all
    s["backing_vocals"] = np.hstack([s["backing_vocals"][:, :1]] * 2)
    to_lead, to_backing = voices.moves(s, parse_lrc("[00:06.00]<00:06.00>words <00:11.00>"))
    assert at(to_lead, 8) == pytest.approx(1)
    assert at(to_lead, 2) == 0  # a woo-oh that is not in the lyrics
    assert to_backing.max() == 0
