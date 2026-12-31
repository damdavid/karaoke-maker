import subprocess

import numpy as np
import pytest

from karaoke_maker import separation


@pytest.fixture
def fake_models(monkeypatch):
    calls = []

    def run(model, mix):
        calls.append(model)
        if model == separation.STEM_MODEL:
            return {"vocals": mix * 0.2, "drums": mix * 0.3, "bass": mix * 0.1, "other": mix * 0.35}
        return {"vocals": mix * 0.5, "instrumental": mix * 0.5}

    monkeypatch.setattr(separation, "_run", run)
    return calls


def test_stems_add_up_to_the_song(fake_models):
    mix = np.random.default_rng(1).uniform(-1, 1, (1000, 2)).astype(np.float32)
    stems = separation.split(mix, "bs")
    assert set(stems) == set(separation.STEMS)
    np.testing.assert_allclose(sum(stems.values()), mix, atol=1e-5)


def test_mix_volumes():
    stems = {name: np.full((4, 2), 0.1, np.float32) for name in separation.STEMS}
    assert separation.karaoke_mix(stems)[0, 0] == pytest.approx(0.4)
    assert separation.karaoke_mix(stems, backing=0)[0, 0] == pytest.approx(0.3)
    assert np.abs(separation.karaoke_mix({k: v * 9 for k, v in stems.items()})).max() == pytest.approx(0.99)


def test_stems_are_reused_until_the_song_or_model_changes(fake_models, tmp_path):
    song = tmp_path / "song.wav"

    def write(freq):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine={freq}:d=0.2:r=48000", str(song)], check=True)

    write(440)
    first = separation.get_stems(song, tmp_path / "stems", "bs")
    again = separation.get_stems(song, tmp_path / "stems", "bs")
    assert len(fake_models) == 2
    np.testing.assert_array_equal(first["other"], again["other"])
    assert abs(len(first["drums"]) - 0.2 * separation.RATE) < 50  # resampled from 48 kHz
    separation.get_stems(song, tmp_path / "stems", "mel")
    write(660)
    separation.get_stems(song, tmp_path / "stems", "mel")
    assert len(fake_models) == 6


def test_unreadable_song(tmp_path):
    (tmp_path / "x.mp3").write_text("not audio")
    with pytest.raises(ValueError, match="could not read"):
        separation.decode(tmp_path / "x.mp3")
