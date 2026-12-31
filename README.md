# karaoke-maker

Turn a song and its lyrics into a karaoke video. The lead vocal is removed, the backing vocals stay, and the words fill with colour as they are sung.

```bash
karaoke-maker song.mp3 lyrics.txt --title "My Song" --artist "Me"
```

1. **Separate**: a karaoke model takes the *lead* vocal out of the mix, then Demucs splits the rest into backing vocals, drums, bass and other.
2. **Time the lyrics**: Whisper (through stable-ts) finds when each word of your lyrics is sung.
3. **Draw**: a scrolling lyric video is made over the song without its lead vocal.

It is a companion to [music-video-maker](https://github.com/damdavid/music-video-maker), whose lyric timing it borrows. Everything runs on your own computer.

## Setup

You need [uv](https://docs.astral.sh/uv/) and `ffmpeg` (any build; on macOS `brew install ffmpeg`).

```bash
git clone https://github.com/damdavid/karaoke-maker.git
cd karaoke-maker
uv sync
uv run karaoke-maker --help
```

The first run downloads the models: about 300 MB for separation (to `~/.cache/karaoke-maker`) and 1.5 GB for Whisper `medium` (to `~/.cache/whisper`). An Apple silicon Mac or an NVIDIA GPU makes separation much faster.

## Using it

```bash
uv run karaoke-maker song.mp3 lyrics.txt
```

`lyrics.txt` has one sung line per line. Section tags such as `[Chorus]` are ignored, and words in `(parentheses)` are coloured as backing vocals. Everything goes into `song-karaoke/`:

| File | What |
|---|---|
| `karaoke.mp4` | the video |
| `karaoke.wav` | its sound: the song without the lead vocal |
| `lyrics.lrc` | the word timing |
| `stems/` | `lead_vocals`, `backing_vocals`, `drums`, `bass`, `other` (they add up to the original song), and `all_vocals` |

**Fixing the timing.** Edit `lyrics.lrc` (each word has a `<mm:ss.xx>` start time), then pass it in place of the text. The stems are reused and the timing is taken as it is, so only the video is made again:

```bash
uv run karaoke-maker song.mp3 song-karaoke/lyrics.lrc
```

Any `.lrc` works, including ones that only time whole lines.

**Checking a part first.** `--start 60 --duration 20` writes a 20 second `preview.mp4`.

### Options

| Option | |
|---|---|
| `--backing 0.5` | volume of the backing vocals; `0` removes every voice |
| `--lead 0.15` | leaves a quiet lead vocal as a guide |
| `--model mel` | another karaoke model, to try if the default leaves the lead in or takes the backing out |
| `--fast` | skips fine-tuning the word timing, the slowest step |
| `--background cover.jpg` | a picture behind the words, blurred and darkened |
| `--size` | `720p`, `1080p` (default) or `4k` |
| `--language es`, `--font file.ttf` | for lyrics in other languages and scripts |
| `--title`, `--artist` | a title card, shown if the singing starts at least 3 seconds in |

## How well does it work?

Telling a lead singer from backing singers is hard, and no model always gets it right. It works best when one voice clearly leads. Where the lead is doubled or stacked in harmony, as in many choruses, some of it can stay behind, or some backing can go with it. Try `--model mel`, and if voices still get in the way, `--backing 0` gives a clean instrumental.

## Development

```bash
uv run pytest
```

The tests use stand-ins for the models, so they download nothing. `separation.py` makes the stems, `alignment.py` times the words, `lyrics.py` reads and writes LRC, `render.py` draws the frames.

## Licence

[MIT](LICENSE) for this code. The models are downloaded from their authors and have their own terms. Only publish karaoke versions of songs you have the rights to.
