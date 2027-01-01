import json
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
    assert len(fake_models) == 3
    np.testing.assert_array_equal(first["other"], again["other"])
    assert abs(len(first["drums"]) - 0.2 * separation.RATE) < 50  # resampled from 48 kHz
    separation.get_stems(song, tmp_path / "stems", "mel")
    write(660)
    separation.get_stems(song, tmp_path / "stems", "mel")
    assert len(fake_models) == 9


def test_unreadable_song(tmp_path):
    (tmp_path / "x.mp3").write_text("not audio")
    with pytest.raises(ValueError, match="could not read"):
        separation.decode(tmp_path / "x.mp3")


def test_guide_is_heard_only_where_the_band_stops():
    rate = separation.RATE
    noise = np.random.default_rng(2).normal(0, 0.1, (10 * rate, 2)).astype(np.float32)
    stems = {name: np.zeros_like(noise) for name in separation.STEMS}
    stems["drums"] = noise.copy()
    stems["drums"][4 * rate : 6 * rate] = 0  # the band stops for two seconds
    stems["drums"][8 * rate : 8 * rate + rate // 10] = 0  # a moment between two hits
    stems["lead_vocals"] = np.full_like(noise, 0.1)
    gaps = separation.gap_guide(stems["drums"], stems["lead_vocals"])
    assert gaps[int(4.5 * rate) : int(5.5 * rate)].min() == pytest.approx(1)
    assert gaps[: int(3.7 * rate)].max() == gaps[int(6.3 * rate) :].max() == 0
    assert np.abs(np.diff(gaps)).max() < 0.001  # no clicks
    mix = separation.karaoke_mix(stems, guide=0.3)
    assert mix[5 * rate, 0] == pytest.approx(0.03)
    np.testing.assert_array_equal(mix[: 3 * rate], stems["drums"][: 3 * rate])
    assert separation.karaoke_mix(stems, lead=0.5, guide=0.3)[5 * rate, 0] == pytest.approx(0.05)


def test_no_guide_where_nobody_sings():
    band = np.full((separation.RATE * 4, 2), 0.1, np.float32)
    band[separation.RATE * 2 :] = 0
    assert separation.gap_guide(band, np.zeros_like(band)).max() == 0


def test_older_stems_only_get_the_new_step(fake_models, tmp_path):
    song = tmp_path / "song.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=440:d=0.2:r=44100", str(song)], check=True)
    first = separation.get_stems(song, tmp_path / "stems", "bs")
    marker = tmp_path / "stems" / "stems.json"
    old = json.loads(marker.read_text())
    del old["recipe"]
    marker.write_text(json.dumps(old))
    fake_models.clear()
    again = separation.get_stems(song, tmp_path / "stems", "bs")
    assert fake_models == [separation.KARAOKE_MODELS["bs"]]
    assert separation.up_to_date(tmp_path / "stems")
    np.testing.assert_allclose(sum(again.values()), sum(first.values()), atol=1e-5)


def test_centred_voices_without_a_lead_are_the_lead():
    rate = separation.RATE
    rng = np.random.default_rng(3)
    one, two = (rng.normal(0, 0.1, (12 * rate, 1)).astype(np.float32) for _ in range(2))
    centred, wide = np.hstack([one, one]), np.hstack([one, two])
    band = np.hstack([two, one])
    lead = np.zeros_like(centred)
    lead[: 6 * rate] = centred[: 6 * rate]  # a lead for six seconds, then none is found
    found = separation.leaderless(lead, centred, band)
    assert found[: 5 * rate].max() == 0 and found[8 * rate :].min() == pytest.approx(1)
    assert separation.leaderless(lead, wide, band).max() == 0
