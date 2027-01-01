# karaoke-maker

Turn a song and its lyrics into a karaoke video. The lead vocal is removed, the backing vocals stay, and the words fill with colour as they are sung.

```bash
karaoke-maker song.mp3 lyrics.txt --title "My Song" --artist "Me"
```

1. **Separate**: a karaoke model takes the *lead* vocal out of the mix, Demucs splits the rest into backing vocals, drums, bass and other, and the karaoke model then sorts the voices once more without the band in the way.
2. **Time the lyrics**: Whisper (through stable-ts) finds when each word of your lyrics is sung.
3. **Draw**: a scrolling lyric video is made over the song without its lead vocal.

It is a companion to [music-video-maker](https://github.com/damdavid/music-video-maker), whose lyric timing it borrows. Everything runs on your own computer; the internet is only used to download the models and, if you give it one, a YouTube video's sound.

## Setup

You need [uv](https://docs.astral.sh/uv/) and `ffmpeg` (any build; on macOS `brew install ffmpeg`).

```bash
git clone https://github.com/damdavid/karaoke-maker.git
cd karaoke-maker
uv sync
uv run karaoke-maker --help
```

The first run downloads the models: about 300 MB for separation (to `~/.cache/karaoke-maker`) and 1.5 GB for Whisper `medium` (to `~/.cache/whisper`). An Apple silicon Mac or an NVIDIA GPU makes separation much faster.

## The web page

```bash
uv run karaoke-maker --web
```

This opens a page in your browser, served from your own computer. Add a song and its lyrics, wait while it is separated and timed, then:

- **Mix**: set the backing, lead and gap-guide volumes while you listen.
- **Timing**: click a line to hear it, nudge it, start it at the moment you are hearing, or correct its words. Say whether a line is lead or backing when the model got it wrong.
- **Video**: pick a size and a background picture, make the video, watch it and download it.

Songs are kept in the `songs` folder where you started it (`--songs FOLDER` changes that, `--port` the port). Songs made on the command line show up too, if the sound file and its `-karaoke` folder are both in there. The page only answers this computer.

## The command line

```bash
uv run karaoke-maker song.mp3 lyrics.txt
```

`lyrics.txt` has one sung line per line. Section tags such as `[Chorus]` are ignored. Everything goes into `song-karaoke/`:

| File | What |
|---|---|
| `karaoke.mp4` | the video |
| `karaoke.wav` | its sound: the song without the lead vocal |
| `lyrics.lrc` | the word timing |
| `stems/` | `lead_vocals`, `backing_vocals`, `drums`, `bass`, `other` (they add up to the original song), and `all_vocals` |

**Lead or backing?** The model decides which voice is the lead, and sometimes gets it wrong. Marks in the lyrics overrule it, for whole lines or single words:

| In the lyrics | What happens while it is sung |
|---|---|
| `{never let you go}` | lead: every voice is removed (the braces are not shown) |
| `(never let you go)` | backing: every voice is kept, and the words are coloured as backing |
| `never let you go` | the model decides |

The marks work in plain lyrics and in `.lrc` files. They change the karaoke sound, not the files in `stems/`.

**Fixing the timing.** Edit `lyrics.lrc` (each word has a `<mm:ss.xx>` start time), then pass it in place of the text. The stems are reused and the timing is taken as it is, so only the video is made again:

```bash
uv run karaoke-maker song.mp3 song-karaoke/lyrics.lrc
```

Any `.lrc` works, including ones that only time whole lines.

**When the band stops.** Some songs leave the singer alone for a line, which would be near silence once the lead vocal is gone. In those gaps the lead stays in quietly, as a guide. `--gap-guide 0` turns this off, and a higher number makes it louder.

**From YouTube.** A YouTube address works in place of the file; the title and artist are filled in from the video, and the output folder is made where you are:

```bash
uv run karaoke-maker "https://www.youtube.com/watch?v=..." lyrics.txt
```

This needs [Deno](https://deno.com) (`brew install deno`) or Node 22+. [YouTube's terms](https://www.youtube.com/static?template=terms) do not allow downloading without permission from YouTube or the rights holder, so use it for your own songs or ones you have permission for. If you have the original file, use that: it sounds better. When YouTube changes something and downloads start failing, `uv lock --upgrade-package yt-dlp && uv sync` usually fixes it.

**Checking a part first.** `--start 60 --duration 20` writes a 20 second `preview.mp4`.

### Options

| Option | |
|---|---|
| `--backing 0.5` | volume of the backing vocals; `0` removes every voice |
| `--gap-guide 0.3` | volume of the lead vocal where the band stops playing; `0` leaves those gaps empty |
| `--lead 0.15` | leaves a quiet lead vocal all the way through |
| `--model mel` | another karaoke model, to try if the default leaves the lead in or takes the backing out |
| `--fast` | skips fine-tuning the word timing, the slowest step |
| `--background cover.jpg` | a picture behind the words, blurred and darkened |
| `--size` | `720p`, `1080p` (default) or `4k` |
| `--language es`, `--font file.ttf` | for lyrics in other languages and scripts |
| `--title`, `--artist` | a title card, shown if the singing starts at least 3 seconds in |

## How well does it work?

Telling a lead singer from backing singers is hard, and no model always gets it right. It works best when one voice clearly leads. Where the lead is doubled or stacked in harmony, as in many choruses, some of it can stay behind, or some backing can go with it. Mark those lines as [lead or backing](#the-command-line) yourself. Try `--model mel`, and if voices still get in the way, `--backing 0` gives a clean instrumental.

## Development

```bash
uv run pytest
```

The tests use stand-ins for the models, so they download nothing. `separation.py` makes the stems and the karaoke mix, `youtube.py` fetches a video's sound, `alignment.py` times the words, `lyrics.py` reads and writes LRC, `voices.py` applies the lead and backing marks, `render.py` draws the frames and `pipeline.py` joins these steps. `server.py` serves the page in `web/` and runs each slow step as its own process (`job.py`).

## Licence

[MIT](LICENSE) for this code. The models are downloaded from their authors and have their own terms. Only publish karaoke versions of songs you have the rights to.
