"""Splits a song into lead vocal, backing vocals, drums, bass and other.

An ordinary stem splitter puts every voice in one "vocals" stem. So a karaoke model, trained to tell the lead singer from
the backing singers, first takes the lead out of the mix, and Demucs then splits what is left: its "vocals" are the backing
vocals. Each step only ever divides its input, so the stems always add back up to the original song.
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


def split(mix: np.ndarray, model: str) -> dict[str, np.ndarray]:
    lead = _run(KARAOKE_MODELS[model], mix)["vocals"]
    rest = mix - lead
    parts = _run(STEM_MODEL, rest)
    stems = {"lead_vocals": lead, "backing_vocals": parts["vocals"], "drums": parts["drums"], "bass": parts["bass"]}
    stems["other"] = rest - stems["backing_vocals"] - stems["drums"] - stems["bass"]
    return stems


def get_stems(audio: Path, folder: Path, model: str) -> dict[str, np.ndarray]:
    """The song's stems, reused from `folder` when they were made from this very file with this model."""
    key = {"audio": hashlib.sha256(audio.read_bytes()).hexdigest(), "models": [KARAOKE_MODELS[model], STEM_MODEL]}
    marker = folder / "stems.json"
    paths = {name: folder / f"{name}.wav" for name in STEMS}
    if marker.exists() and json.loads(marker.read_text()) == key and all(p.exists() for p in paths.values()):
        return {name: sf.read(p, dtype="float32", always_2d=True)[0] for name, p in paths.items()}
    stems = split(decode(audio), model)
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

    def level(x: np.ndarray) -> np.ndarray:
        power = (x[: count * hop] ** 2).reshape(count, -1).mean(axis=1)
        window = min(count, 15)  # 0.3 s, so the space between two drum hits is not a gap
        return 10 * np.log10(np.convolve(power, np.ones(window) / window, "same")[:count] + 1e-10)

    band, voice = level(accompaniment), level(lead)
    usual = np.percentile(band, 75)
    gap = (band < usual - GAP_DB) & (voice > usual - 20) & (voice > band)
    # Breaths inside a gap do not end it, and a moment's dip does not start one.
    for value, shortest in ((False, 20), (True, 15)):
        edges = [0, *(np.flatnonzero(np.diff(gap)) + 1), count]
        for a, b in zip(edges, edges[1:]):
            if gap[a] == value and b - a < shortest and a > 0 and b < count:
                gap[a:b] = not value
    fade = np.hanning(9)[1:-1]
    soft = np.convolve(gap.astype(np.float32), fade / fade.sum(), "same")[:count]
    return np.interp(np.arange(len(lead)), np.arange(count) * hop + hop / 2, soft).astype(np.float32)


def karaoke_mix(stems: dict[str, np.ndarray], backing: float = 1.0, lead: float = 0.0, guide: float = 0.0) -> np.ndarray:
    """The song without its lead. Volumes go from 0 (silent) to 1 (as recorded); `guide` is the lead's volume where the band stops."""
    band = stems["drums"] + stems["bass"] + stems["other"] + backing * stems["backing_vocals"]
    volume = lead
    if guide > lead:
        volume = lead + (guide - lead) * gap_guide(band, stems["lead_vocals"])[:, None]
    out = band + volume * stems["lead_vocals"]
    peak = float(np.abs(out).max()) if len(out) else 0.0
    return out * (0.99 / peak) if peak > 0.99 else out
