"""Draws the lyric video and pipes it to ffmpeg.

The lyrics are one tall column that scrolls so the line being sung sits in the middle, with the next lines already readable
below it. Each word fills with colour as it is sung. Frames are drawn here rather than with ffmpeg's subtitle filters because
many ffmpeg builds (Homebrew's among them) come without libass.
"""

import subprocess
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from karaoke_maker.lyrics import Line

SIZES = {"720p": (1280, 720), "1080p": (1920, 1080), "4k": (3840, 2160)}
FONTS = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)
UNSUNG, SUNG = (255, 255, 255), (255, 205, 60)
BACKING_UNSUNG, BACKING_SUNG = (165, 190, 225), (110, 215, 255)
SCROLL_S = 0.4
# How far ahead of its first word a line moves to the middle, when the line before it leaves room.
LEAD_IN_S = 1.5
# A break at least this long gets a countdown before the singing resumes.
COUNTDOWN_GAP_S = 5.0
COUNTDOWN_S = 3
TITLE_MIN_S = 3.0


def load_font(path: Path | None, size: int) -> ImageFont.FreeTypeFont:
    if path:
        return ImageFont.truetype(str(path), size)
    for candidate in FONTS:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size)


def _ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


@dataclass
class _Row:
    """One row of text on screen: its two colourings and where each word sits (x0, x1, start, end)."""

    y: int
    x: int
    alpha: np.ndarray  # (h, w, 1) glyph coverage, 0-1
    shade: np.ndarray  # (h, w, 1) shadow coverage, 0-1
    unsung: np.ndarray  # (h, w, 3)
    sung: np.ndarray
    spans: list[tuple[float, float, float, float]]

    def fill(self, t: float) -> int:
        """How many pixels from the left have been sung by time `t`."""
        x = 0.0
        for x0, x1, start, end in self.spans:
            if t < start:
                break
            x = x1 if t >= end else x0 + (x1 - x0) * (t - start) / (end - start)
        return round(x)


def wrap(widths: list[float], space: float, limit: float) -> list[range]:
    """Splits words into the fewest rows that fit, then evens the rows out so none is left with a lone word."""

    def pack(room: float) -> list[range]:
        rows, first, used = [], 0, 0.0
        for i, w in enumerate(widths):
            if i > first and used + space + w > room:
                rows.append(range(first, i))
                first, used = i, w
            else:
                used += w + (space if i > first else 0)
        return [*rows, range(first, len(widths))]

    rows = pack(limit)
    room = limit
    while len(rows) > 1 and room > limit * 0.4 and len(tighter := pack(room - limit * 0.04)) == len(rows):
        rows, room = tighter, room - limit * 0.04
    return rows


class Scene:
    """Everything needed to draw the frame at any time `t`."""

    def __init__(self, lines: list[Line], size: tuple[int, int], title: str = "", artist: str = "", background: Path | None = None, font: Path | None = None):
        self.lines = lines
        self.w, self.h = size
        self.unit = self.h / 1080
        self.font = load_font(font, round(76 * self.unit))
        self.font_path = font
        self.base = self._background(background)
        self.rows: list[list[_Row]] = []
        self.centres: list[float] = []
        y = 0.0
        row_h = 96 * self.unit
        for line in lines:
            rows = self._layout(line, y, row_h)
            self.rows.append(rows)
            self.centres.append(y + row_h * len(rows) / 2)
            y += row_h * len(rows) + 44 * self.unit
        self.moves = self._moves()
        self.first = lines[0].start if lines else 0.0
        self.title = self._title(title, artist) if self.first >= TITLE_MIN_S and (title or artist) else None
        # The title leaves in time for the first line and its countdown to be read.
        self.title_end = max(TITLE_MIN_S - 0.5, self.first - COUNTDOWN_S - 1.0)
        self._last: tuple[object, bytes] | None = None

    def _background(self, path: Path | None) -> np.ndarray:
        if path:
            picture = ImageOps.fit(ImageOps.exif_transpose(Image.open(path)).convert("RGB"), (self.w, self.h))
            picture = picture.filter(ImageFilter.GaussianBlur(6 * self.unit))
            return np.asarray(picture, np.float32) * 0.38
        y = np.linspace(0, 1, self.h)[:, None, None]
        x = np.linspace(-1, 1, self.w)[None, :, None]
        glow = np.exp(-((x * 1.1) ** 2) - ((y - 0.5) * 2.2) ** 2)
        base = np.array([14, 12, 34]) * (1 - y) + np.array([34, 14, 52]) * y + glow * np.array([26, 22, 58])
        # A little noise hides the banding that a dark gradient shows once compressed.
        noise = np.random.default_rng(0).uniform(-1.2, 1.2, (self.h, self.w, 1))
        return np.clip(base + noise, 0, 255).astype(np.float32)

    def _layout(self, line: Line, y: float, row_h: float) -> list[_Row]:
        texts = [w.shown for w in line.words]
        space = self.font.getlength(" ")
        widths = [self.font.getlength(t) for t in texts]
        limit = self.w * 0.88
        font = self.font
        if widths and max(widths) > limit:  # a single word wider than the screen
            font = load_font(self.font_path, max(8, int(font.size * limit / max(widths))))
            space, widths = font.getlength(" "), [font.getlength(t) for t in texts]
        pad = round(14 * self.unit)
        rows = []
        for r, group in enumerate(wrap(widths, space, limit)):
            width = sum(widths[i] for i in group) + space * (len(group) - 1)
            box = (int(width) + 2 * pad + 2, round(row_h) + 2 * pad)
            mask = Image.new("L", box, 0)
            draw = ImageDraw.Draw(mask)
            unsung = np.empty((box[1], box[0], 3), np.float32)
            sung = np.empty_like(unsung)
            unsung[:], sung[:] = UNSUNG, SUNG
            spans, x = [], float(pad)
            for i in group:
                word = line.words[i]
                draw.text((x, box[1] / 2), word.shown, font=font, fill=255, anchor="lm")
                if word.voice == "backing":
                    a, b = int(x - space / 2), int(x + widths[i] + space / 2)
                    unsung[:, max(0, a) : b], sung[:, max(0, a) : b] = BACKING_UNSUNG, BACKING_SUNG
                spans.append((x, x + widths[i], word.start, word.end))
                x += widths[i] + space
            shade = np.asarray(mask.filter(ImageFilter.GaussianBlur(5 * self.unit)), np.float32)[..., None] / 255
            alpha = np.asarray(mask, np.float32)[..., None] / 255
            rows.append(_Row(round(y + r * row_h) - pad, round((self.w - box[0]) / 2), alpha, np.clip(shade * 1.5, 0, 0.75), unsung, sung, spans))
        return rows

    def _moves(self) -> list[float]:
        """When the column starts scrolling to each line."""
        moves: list[float] = []
        for i, line in enumerate(self.lines):
            earliest = self.lines[i - 1].end if i else 0.0
            at = min(max(earliest, line.start - LEAD_IN_S), line.start - SCROLL_S / 2)
            moves.append(max(at, moves[-1]) if moves else at)
        return moves

    def _title(self, title: str, artist: str) -> np.ndarray:
        layer = Image.new("RGBA", (self.w, self.h), (255, 255, 255, 0))
        draw = ImageDraw.Draw(layer)
        for text, size, y, colour in ((title, 112, 0.45, UNSUNG), (artist, 60, 0.57, SUNG)):
            if text:
                font = load_font(self.font_path, round(size * self.unit))
                if (length := font.getlength(text)) > self.w * 0.88:
                    font = load_font(self.font_path, max(8, int(font.size * self.w * 0.88 / length)))
                draw.text((self.w / 2, self.h * y), text, font=font, fill=(*colour, 255), anchor="mm")
        return np.asarray(layer, np.float32)

    def focus(self, t: float) -> tuple[int, float]:
        """The line in the middle at `t`, and the column position (px) that is at the middle of the screen."""
        i = max(0, bisect_right(self.moves, t) - 1)
        if i == 0:
            return 0, self.centres[0]
        k = _ease((t - self.moves[i]) / SCROLL_S)
        return i, self.centres[i - 1] + (self.centres[i] - self.centres[i - 1]) * k

    def countdown(self, t: float) -> int:
        """Beats left (3, 2, 1) before singing resumes after a long break, else 0."""
        i = bisect_right([line.start for line in self.lines], t)
        if i == len(self.lines):
            return 0
        left = self.lines[i].start - t
        gap = self.lines[i].start - (max(line.end for line in self.lines[:i]) if i else 0.0)
        return int(np.ceil(left)) if gap >= COUNTDOWN_GAP_S and left <= COUNTDOWN_S else 0

    def frame(self, t: float) -> bytes:
        title = lyrics = 0.0
        if self.title is not None:
            title = min(1.0, t / 0.6) * (1 - _ease((t - self.title_end + 0.5) / 0.5))
            lyrics = _ease((t - self.title_end) / 0.5)
        elif self.lines:
            lyrics = 1.0
        visible, position, dots = [], 0.0, 0
        if self.lines and lyrics > 0:
            focus, position = self.focus(t)
            lyrics *= 1 - _ease((t - self.lines[-1].end - 1.0) / 1.0)
            dots = self.countdown(t)
            for i in range(max(0, focus - 2), min(len(self.lines), focus + 5)):
                distance = abs(self.centres[i] - position) / self.h
                strength = lyrics * (1 - _ease((distance - 0.27) / 0.16))
                if i < focus:
                    strength *= 1 - 0.65 * _ease((t - self.moves[focus]) / SCROLL_S)
                elif i > focus:
                    strength *= 0.75
                if strength > 0.01:
                    visible += [(i, r, round(strength, 2), row.fill(t)) for r, row in enumerate(self.rows[i])]
        # Between words nothing moves, and an unchanged frame is not drawn again.
        state = (round(title, 2), round(position), dots, tuple(visible))
        if self._last and self._last[0] == state:
            return self._last[1]
        canvas = self.base.copy()
        if title > 0:
            alpha = self.title[..., 3:] / 255 * title
            canvas = canvas * (1 - alpha) + self.title[..., :3] * alpha
        for i, r, strength, fill in visible:
            self._paste(canvas, self.rows[i][r], position, strength, fill)
        if dots:
            self._dots(canvas, dots)
        data = np.clip(canvas, 0, 255).astype(np.uint8).tobytes()
        self._last = (state, data)
        return data

    def _paste(self, canvas: np.ndarray, row: _Row, position: float, strength: float, fill: int) -> None:
        top = row.y - round(position) + self.h // 2
        y0, y1 = max(0, top), min(self.h, top + row.alpha.shape[0])
        x0, x1 = max(0, row.x), min(self.w, row.x + row.alpha.shape[1])
        if y0 >= y1 or x0 >= x1:
            return
        cut = (slice(y0 - top, y1 - top), slice(x0 - row.x, x1 - row.x))
        colour = row.unsung[cut].copy()
        edge = max(0, fill - (x0 - row.x))
        colour[:, :edge] = row.sung[cut][:, :edge]
        area = canvas[y0:y1, x0:x1]
        area *= 1 - row.shade[cut] * strength
        alpha = row.alpha[cut] * strength
        area += (colour - area) * alpha

    def _dots(self, canvas: np.ndarray, count: int) -> None:
        radius, gap = 13 * self.unit, 52 * self.unit
        cy = self.h * 0.12
        for n in range(COUNTDOWN_S):
            cx = self.w / 2 + (n - (COUNTDOWN_S - 1) / 2) * gap
            y0, x0, r = int(cy - radius - 2), int(cx - radius - 2), int(2 * radius + 4)
            yy, xx = np.mgrid[y0 : y0 + r, x0 : x0 + r]
            alpha = np.clip(radius - np.hypot(xx - cx, yy - cy) + 0.5, 0, 1)[..., None]
            if n >= count:
                alpha = alpha * 0.2
            area = canvas[y0 : y0 + r, x0 : x0 + r]
            area += (np.array(SUNG, np.float32) - area) * alpha


def render(scene: Scene, audio: Path, out: Path, start: float, seconds: float, fps: int = 30, on_progress=None) -> None:
    """Writes the MP4: the song from `start` for `seconds`, with `audio` as its sound."""
    tmp = out.with_name(f".{out.stem}.tmp.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{scene.w}x{scene.h}", "-r", str(fps), "-i", "-"]
    cmd += ["-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(audio), "-map", "0:v", "-map", "1:a"]
    cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(tmp)]
    frames = max(1, round(seconds * fps))
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        try:
            for n in range(frames):
                process.stdin.write(scene.frame(start + n / fps))
                if on_progress and n % fps == 0:
                    on_progress(n / frames)
            process.stdin.close()
        except BrokenPipeError:
            pass  # ffmpeg has stopped and printed why
        if process.wait():
            raise RuntimeError("ffmpeg could not write the video")
        tmp.replace(out)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        tmp.unlink(missing_ok=True)
