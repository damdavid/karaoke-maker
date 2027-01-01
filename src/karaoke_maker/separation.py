"""Splits a song into lead vocal, backing vocals, drums, bass and other.

An ordinary stem splitter puts every voice in one "vocals" stem. So a karaoke model, trained to tell the lead singer from
the backing singers, first takes the lead out of the mix, and Demucs then splits what is left. With the band out of the way
the karaoke model hears the voices better, so it then sorts them into lead and backing once more (`sort_voices`). Each step only ever divides its input, so the stems always add back up to the original song.
"""

import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 44100
KARAOKE_MODELS = {
    # Takes the lead out most consistently, also in choruses where it is stacked with harmonies.
    "bs": "bs_roformer_karaoke_frazer_becruily.ckpt",
    # Keeps more of the backing, but can take a whole stacked chorus for backing and leave the lead in.
    "mel": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
}
STEM_MODEL = "htdemucs.yaml"
# Goes up when stems are made differently, so that older ones are brought up to date.
RECIPE = 2
STEMS = ("lead_vocals", "backing_vocals", "drums", "bass", "other")
# The separator rescales anything louder than 0.9, which would stop the stems adding up; songs go in just below that.
SAFE_PEAK = 0.89
# How many overlapping windows cover each moment of the song. The model's own 4 takes twice as long and changes the lead stem
# by about 7%, less than the model is off by anyway.
OVERLAP = 2
# The band has stopped when it is this far below its usual level.
GAP_DB = 12
CACHE = Path(os.environ.get("KARAOKE_MAKER_CACHE", Path.home() / ".cache" / "karaoke-maker"))


def decode(audio: Path) -> np.ndarray:
    """The song as float32 (frames, 2) at 44.1 kHz."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(audio), "-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-"]
    done = subprocess.run(cmd, capture_output=True)
    if done.returncode or not done.stdout:
        raise ValueError(f"ffmpeg could not read {audio}: {done.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(done.stdout, np.float32).reshape(-1, 2).copy()


def _run(model: str, mix: np.ndarray) -> dict[str, np.ndarray]:
    from audio_separator.separator import Separator  # slow import

    models = CACHE / "models"
    models.mkdir(parents=True, exist_ok=True)
    roformer = {"segment_size": 256, "override_model_segment_size": False, "batch_size": None, "overlap": OVERLAP, "pitch_shift": 0}
    separator = Separator(log_level=logging.WARNING, model_file_dir=str(models), sample_rate=RATE, mdxc_params=roformer)
    separator.load_model(model)
    peak = float(np.abs(mix).max())
    scale = min(1.0, SAFE_PEAK / peak) if peak else 1.0
    out = {}
    for name, stem in separator.separate_numpy(mix * scale, RATE).items():
        fitted = np.zeros_like(mix)
        n = min(len(mix), len(stem))
        fitted[:n] = stem[:n] / scale
        out[name.lower()] = fitted
    return out


def _level(x: np.ndarray, hop: int, count: int, window: int) -> np.ndarray:
    """Loudness in dB of `count` steps of `hop` frames, averaged over `window` steps."""
    power = (x[: count * hop] ** 2).reshape(count, -1).mean(axis=1)
    window = min(count, window)
    return 10 * np.log10(np.convolve(power, np.ones(window) / window, "same")[:count] + 1e-10)


def _envelope(flag: np.ndarray, hop: int, length: int, shortest_gap: int, shortest_run: int) -> np.ndarray:
    """A flag per step as a volume per frame, with soft edges, and without interruptions or runs shorter than these."""
    flag, count = flag.copy(), len(flag)
    for value, shortest in ((False, shortest_gap), (True, shortest_run)):
        edges = [0, *(np.flatnonzero(np.diff(flag)) + 1), count]
        for a, b in zip(edges, edges[1:]):
            if flag[a] == value and b - a < shortest and a > 0 and b < count:
                flag[a:b] = not value
    fade = np.hanning(9)[1:-1]
    padded = np.pad(flag.astype(np.float32), len(fade) // 2, mode="edge")  # no fade at the ends of the song itself
    soft = np.convolve(padded, fade / fade.sum(), "valid")
    return np.interp(np.arange(length), np.arange(count) * hop + hop / 2, soft).astype(np.float32)


def leaderless(lead: np.ndarray, backing: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Where the model found no lead although strong voices sing in the middle of the stereo picture; one value per frame.

    The models take a doubled lead for a group and file all of it under backing. Real backing is usually spread wide, or
    sung under a lead, and is left alone.
    """
    hop = RATE // 50
    count = len(lead) // hop
    if count < 2:
        return np.zeros(len(lead), np.float32)
    window = 75  # 1.5 s, so that the breaths of a lead do not look like its absence
    voices = _level(backing, hop, count, window)
    centre = _level(backing.mean(axis=1, keepdims=True), hop, count, window)
    sides = _level((backing[:, :1] - backing[:, 1:]) / 2, hop, count, window)
    alone = (_level(lead, hop, count, window) < voices - 12) & (sides < centre - 7) & (voices > _level(band, hop, count, window) - 15) & (voices > -40)
    return _envelope(alone, hop, len(lead), 50, 50)


def sort_voices(stems: dict[str, np.ndarray], model: str) -> dict[str, np.ndarray]:
    """The stems with their voices sorted into lead and backing again."""
    voices = stems["lead_vocals"] + stems["backing_vocals"]
    lead = _run(KARAOKE_MODELS[model], voices)["vocals"]
    backing = voices - lead
    misfiled = backing * leaderless(lead, backing, stems["drums"] + stems["bass"] + stems["other"])[:, None]
    return {**stems, "lead_vocals": lead + misfiled, "backing_vocals": backing - misfiled}


def split(mix: np.ndarray, model: str) -> dict[str, np.ndarray]:
    lead = _run(KARAOKE_MODELS[model], mix)["vocals"]
    rest = mix - lead
    parts = _run(STEM_MODEL, rest)
    stems = {"lead_vocals": lead, "backing_vocals": parts["vocals"], "drums": parts["drums"], "bass": parts["bass"]}
    stems["other"] = rest - stems["backing_vocals"] - stems["drums"] - stems["bass"]
    return sort_voices(stems, model)


def up_to_date(folder: Path) -> bool:
    """Whether the stems there were made the way they are made now."""
    marker = folder / "stems.json"
    return marker.exists() and json.loads(marker.read_text()).get("recipe") == RECIPE


def get_stems(audio: Path, folder: Path, model: str) -> dict[str, np.ndarray]:
    """The song's stems, reused from `folder` when they were made from this very file with this model."""
    key = {"audio": hashlib.sha256(audio.read_bytes()).hexdigest(), "models": [KARAOKE_MODELS[model], STEM_MODEL], "recipe": RECIPE}
    marker = folder / "stems.json"
    paths = {name: folder / f"{name}.wav" for name in STEMS}
    found = json.loads(marker.read_text()) if marker.exists() and all(p.exists() for p in paths.values()) else {}
    stems = None
    if {**found, "recipe": RECIPE} == key:
        stems = {name: sf.read(p, dtype="float32", always_2d=True)[0] for name, p in paths.items()}
        if found == key:
            return stems
        stems = sort_voices(stems, model)  # made before recipe 2, which only added this step
    stems = stems or split(decode(audio), model)
    folder.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)  # written last, so an interrupted run is never mistaken for a finished one
    for name, path in paths.items():
        sf.write(path, stems[name], RATE, subtype="FLOAT")
    marker.write_text(json.dumps(key))
    return stems


def gap_guide(accompaniment: np.ndarray, lead: np.ndarray) -> np.ndarray:
    """Where the band stops and leaves the lead singer alone: 1 in those gaps, 0 elsewhere, with soft edges; one value per frame."""
    hop = RATE // 50
    count = len(lead) // hop
    if count < 2:
        return np.zeros(len(lead), np.float32)

    # Over 0.3 s, so the space between two drum hits is not a gap.
    band, voice = _level(accompaniment, hop, count, 15), _level(lead, hop, count, 15)
    usual = np.percentile(band, 75)
    gap = (band < usual - GAP_DB) & (voice > usual - 20) & (voice > band)
    # Breaths inside a gap do not end it, and a moment's dip does not start one.
    return _envelope(gap, hop, len(lead), 20, 15)


def karaoke_mix(stems: dict[str, np.ndarray], backing: float = 1.0, lead: float = 0.0, guide: float = 0.0) -> np.ndarray:
    """The song without its lead. Volumes go from 0 (silent) to 1 (as recorded); `guide` is the lead's volume where the band stops."""
    band = stems["drums"] + stems["bass"] + stems["other"] + backing * stems["backing_vocals"]
    volume = lead
    if guide > lead:
        volume = lead + (guide - lead) * gap_guide(band, stems["lead_vocals"])[:, None]
    out = band + volume * stems["lead_vocals"]
    peak = float(np.abs(out).max()) if len(out) else 0.0
    return out * (0.99 / peak) if peak > 0.99 else out
