# youtube generator: CS paper explainer videos

Production files for a YouTube channel that explains representative computer
science papers of the last five years. Each episode is animated entirely in
Manim on a dark background, narrated in English, and shipped with English and
Traditional Chinese subtitle files.

Until 2026-12 this repository held an ambient lofi shorts pipeline. That code is
kept at the tag `lofi-shorts-final`.

## Layout

| Path | Contents |
|------|----------|
| `series-plan.md`, `topics.md` | Series and episode plan, topic candidates |
| `research/` | Notes behind the topic and voice choices |
| `s4/ep01/` | Series 4 (3D reconstruction), episode 1: Instant-NGP (arXiv:2201.05989) |
| `voice/` | Narration tools: TTS batch scripts, audio checks, subtitle writer |

Inside an episode folder:

| Path | Contents |
|------|----------|
| `outline.md`, `facts.md` | Episode outline and the paper facts it relies on, with page references |
| `script.json` | One entry per narration line: `id`, `seg`, `en` (narration and English subtitle), `zh` (Chinese subtitle), `src` |
| `exp/` | Our own experiments. Every measured number on screen is read from these result files |
| `manim/` | One scene per segment (`segN.py`), shared style and timing code (`common.py`), `render.py` |
| `audio/timings.json` | Start and end time of every narration line; the scenes are timed against it |
| `out/*.srt` | Subtitles |
| `assemble.sh` | Joins the rendered segments with the narration track |

Rendered video, narration audio, experiment images, Python environments and the
paper PDFs are not tracked (see `.gitignore`).

## Building an episode

Commands are run from the repository root unless a `cd` is shown. Needs Manim
Community (0.22 was used), a LaTeX install, ffmpeg, and the TTS environments
described in `voice/en/README.md`.

1. Experiments (about 45 minutes on one RTX 5070 Ti), see `s4/ep01/exp/README.md`:

   ```bash
   cd s4/ep01/exp
   ../../../voice/.venv-voxcpm/Scripts/python.exe run_all.py --fresh
   ```

2. Narration. `tts_batch_en_vox.py` reads `script.json` and writes the audio and
   timeline into `--out`; the narration in use lives in the episode's `audio/` folder:

   ```bash
   cd voice
   .venv-voxcpm/Scripts/python.exe tts_batch_en_vox.py --script ../s4/ep01/script.json --out ../s4/ep01/audio_voxD
   ```

   The voice is cloned from one fixed reference recording, `voice/ref/en_voice_D.wav`
   (local only). Use the same file for every episode.

3. Render each segment, 1 to 9 (`--draft` gives a quick 480p preview):

   ```bash
   cd s4/ep01/manim
   python render.py 4
   ```

4. Assemble and write subtitles:

   ```bash
   bash s4/ep01/assemble.sh
   cd voice
   .venv-voxcpm/Scripts/python.exe make_srt.py --timings ../s4/ep01/audio/timings.json --script ../s4/ep01/script.json --prefix ../s4/ep01/out/ep01
   ```

Scene code never hard-codes seconds: each line waits for its cue from
`timings.json`. Details are in `s4/ep01/manim/README.md`.

## Source rules

- No 3Blue1Brown assets: no pi characters, music or scene code.
- Figures and tables from papers are redrawn and carry a source tag with the page.
  No screenshots.
- Results shown on screen come from code written for this channel. The official
  Instant-NGP code is under the NVIDIA Source Code License (non-commercial) and
  is not used.
- Every number on screen is computed or read from a result file at render time.

## License

MIT, see `LICENSE`.
