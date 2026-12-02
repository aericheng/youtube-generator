# Explainer autopilot runbook

Background production of the "Redrawn Papers" explainer episodes (YouTube channel id `UCz4Rww8pgZa87S2tqUNhWDQ`).
A scheduled Claude task (desktop app task `explainer-autopilot`, every 3 hours) runs the protocol below.
The user set it up on 2026-12-03: "建起來 從第三集開始"; cadence one episode per week ("改成一週一部就好").
Reply to the user in 繁體中文 (Taiwan usage); keep technical terms in English. The user's English name is Cheng, Ming-Siang.

## 0. Standing decisions (do not change without the user)

- Quality bar: every episode at the same standard as s4/ep01 and s4/ep02 (the user: 「每一集都和第一集一樣嚴謹同個標準」).
  Use **s4/ep02 as the template** for every file: `facts.md`, `outline.md`, `exp/SPEC.md`, `exp/README.md`,
  `exp/judgement.json`, `script.json` (fields `id, seg, en, zh, say_en?, src, visual`), `script.notes.md`,
  `manim/` (`README.md`, `common.py`, `timeline.py`, `render.py`, `qa_frames.py`, `est_timings_en.py`, `segN.py`),
  `assemble.sh`, `description.md`, `description.youtube.txt`.
- Style A: pure Manim, dark background, 3Blue1Brown-like structure, no mascot. **No 3Blue1Brown material of any kind.**
- English narration and English on-screen text; subtitles: Traditional Chinese (zh-Hant) and English srt.
- Voice: VoxCPM2 voice D, fixed reference `voice/ref/en_voice_D.wav`. Never change or redesign the voice.
- Paper figures and tables are always **redrawn** and credited ("Redrawn from …"), never screenshots.
  Results shown are only from **our own code** (pure PyTorch etc.). Never use the authors' official code, weights,
  datasets or images; check the license notes in facts.md (Instant-NGP: NVIDIA Source Code License, non-commercial).
  Do not download third-party images or code. Allowed downloads: the queued paper's arXiv PDF only (user approved).
- On-screen tags: Paper / Redrawn from / Our experiment / Computed / Our reading / Illustration (see ep02 manim/README.md).
- Readability: on-screen text ≤ ~3 words/s or visible ≥ ~4 s; nothing in the bottom 12% (subtitle area);
  no static frame > 5 s; emphasis colour white only; palette as in ep02 `manim/README.md`.
- Experiments: thresholds pre-registered in `exp/SPEC.md` **before** running; `exp/judgement.json` decides the
  narration branches; report honestly when the paper's claim does not hold in our setup. 3 seeds, mean ± sample std.
- YouTube: upload **unlisted** only (user approved automatic unlisted upload with captions). Never make a video
  public — the user does that. Never delete videos. The only `publish.py` subcommands the autopilot may run are
  `whoami` and `upload --privacy unlisted`; never run `hide-old` or `set-privacy`. Titles: give 3 options in the completion notice and upload
  with option 1; the user may rename in Studio.
- Git: **never commit or push** (the user asks for that explicitly). Never add any Claude/Anthropic attribution.
- Never kill a process you did not start (check full CommandLine first). Never print anything under `secrets/`.
- The user mostly watches on a phone: deliver MP4 / JPG, never HTML or mp3.
- Monetisation policy: YouTube does not monetise templated mass-produced content — each episode must be a real,
  individually researched explainer; never reuse a script skeleton across papers.

## 1. Every run (protocol)

1. `cd "C:/Users/user/Desktop/dev/youtube generator"`. Read `autopilot/state.json`.
   - `paused: true` → run the quota gate once anyway (it refreshes `heartbeat.txt`, so the health check does not
     report a deliberate pause as a dead schedule), append a history line `{"at", "result": "paused"}` and stop.
2. Lock: if `state.lock` is set and `lock.since` is less than 4 hours ago → another run is working: stop without
   changing anything. Otherwise set `lock = {"since": <now ISO>, "by": "scheduled run"}` and save.
3. Quota gate: `voice/.venv-voxcpm/Scripts/python.exe autopilot/quota_check.py`.
   Exit 3 → release the lock, append history `{"at", "result": "quota", "detail": <printed line>}`, stop.
   (Limits chosen by the user: week ≥ 70 % or 5 h ≥ 80 % → stop.)
4. Work on `state.current` from its `stage` (section 2). Keep detailed progress in `<ep>/TASK-STATE.md`
   (git-ignored): what is done, what is next, decisions, file:line pointers. Write it after every sub-step.
5. Re-run the quota gate after every stage and at least every ~45 minutes; stop when it says stop, or when this
   run has worked ~3.5 hours. Never stop in the middle of a file write; finish the current sub-step first.
6. Before stopping: update `state.current.stage` and `notes`, release the lock (`lock: null`), append a history
   line `{"at", "ep", "stage_from", "stage_to", "result"}`.

Concurrency: at most 3 subagents at once. Main session orchestrates and judges; implementation and bulk reading go
to `sonnet` subagents; acceptance checks go to fresh `verifier` subagents (never verify your own output; subagents
never use `fork` and never spawn verifiers). Same failure twice → change method; third failure → block (section 4).

## 2. Stages (one episode)

| Stage | Work | Done when (verified by a fresh verifier) |
|---|---|---|
| S1 | Notify start (section 3). Download the arXiv PDF to `<ep>/paper.pdf`. Write `facts.md`: every number, equation, quote with page refs; license notes; what is and is not usable. | Verifier spot-checks ≥ 20 facts against the PDF |
| S2 | `outline.md` (segments, ~10 min, own viewpoint, prerequisite recap of earlier episodes), `exp/SPEC.md` with pre-registered thresholds and decision rules. | Verifier: outline claims traceable to facts.md; SPEC thresholds fixed before any run |
| S3 | Experiments with our own code (GPU: check `nvidia-smi`; if another job uses > 4 GB, do non-GPU stages or stop). `exp/summary.md`, `exp/judgement.json`, `exp/README.md` (deviations listed). | Verifier recomputes key numbers from the CSV/JSON outputs |
| S4 | `script.json` (en, zh, `say_en` where numbers/terms need spoken form, src, visual) + `script.notes.md`. Numbers only from facts.md / judgement.json. | Verifier: every claim ↔ source; zh natural Taiwan Mandarin |
| S5 | Manim segments: copy ep02 `manim/` helpers, write `segN.py` per segment against `audio/timings.est.json`; draft renders. | Per-segment verifier on frames |
| S6 | TTS: `voice/.venv-voxcpm/Scripts/python voice/tts_batch_en_vox.py --script <ep>/script.json --out <ep>/audio`; ASR `voice/check_narration_en.py`; QC `voice/qc_narration_en.py`; re-record real misreads with `--set-seed id=seed` (rewrite `say_en` if a word keeps failing). | ASR WER > 0 lines triaged; QC flags resolved or justified; `audio/timings.json` final |
| S7 | Total re-render on the real timings (draft then 1080p last; log must have no MISSING-DATA/FALLBACK/MISMATCH/TEST-OVERRIDE/SAFE-AREA/OVERLAP/Traceback); fix batched issues. | Per-segment verifiers PASS (timing vs narration, overlaps, bottom 12 %, numbers) |
| S8 | `voice/make_srt.py`; `bash <ep>/assemble.sh`; phone 720p (`ffmpeg -vf scale=1280:720 -crf 23`); `description.md` (EN + 繁中, chapters from segment starts) and `description.youtube.txt` (≤ 5000 UTF-8 bytes, no `<` `>`). | Full-video verifier: frames = sum of segments, audio lag 0, srt inside lines, description facts, chapters |
| S9 | Upload unlisted: `"C:/Users/user/Desktop/dev/lofi-shorts-archive/.venv/Scripts/python.exe" publish/publish.py upload --ep <key e.g. s4e03> --video <ep>/out/<name>.mp4 --title "<option 1>" --desc <ep>/description.youtube.txt --srt zh-Hant=… --srt en=… --privacy unlisted`. Notify done (section 3). Append `{"ep", "video_id", "public": false}` to `done`, pop the next `queue` item into `current` with stage S1. If the queue is empty: set `current: null`, `paused: true`, and notify the user that the queue is finished and new topics are needed. | `publish.py` read-back shows unlisted + both captions |

Cadence: the user wants **one episode per week** (changed from two on 2026-12-03). Record `started` (ISO date) when
an episode enters S1. After S9, the next episode waits: start its S1 only when at least 7 days have passed since the
previous episode's `started`; until then each run just appends history `{"at", "result": "waiting for next week"}`,
refreshes the heartbeat via the quota gate, and stops. If the week's quota stops work first, that is expected —
never exceed the gate to catch up.

## 3. Notifications (to the user's phone)

Use `SendUserFile` with `status: "proactive"`:
- Episode start (S1): a short note file `autopilot/notices/<date>-<ep>-start.md` (create the folder if missing) (paper, plan, expected finish; "reply
  in the app to stop or change the topic").
- Episode done (S9): send `<ep>/out/<name>_phone_720p.mp4` and a note with the unlisted link, the 3 title options, an
  honest known-flaws list, and "publish it in Studio when you are happy".
- Blocked (section 4): a note with what failed and what you need.
Also write a one-line summary as the run's final message.

## 4. When blocked

Blocked = the same sub-task failed after a change of method, a needed decision is a matter of taste or policy, or a
required resource is missing (paper PDF unavailable, GPU busy for > 24 h, license forbids the planned visuals).
Set `state.paused = true` with `state.current.notes` explaining, release the lock, send the blocked notice, stop.
Never work around a standing decision in section 0 to get unblocked.

## 5. Reference

- Earlier episodes' history and lessons: `C:/Users/user/AppData/Local/Claude-Data/claude_pzs8sxrjxfjjc/side-session-notes/local_78149279-c8ab-4670-a00e-d0216745a175/cs-explainer-pilot-2026-11-24-handover.md` (read the rounds 3–8 once per episode).
- Series plan and topic notes: `series-plan.md` (series 4 section), `topics.md`.
- Python for manim: `C:/Users/user/AppData/Roaming/uv/tools/manim/Scripts/python.exe`; voice/ASR tools: `voice/.venv-voxcpm`.
- YouTube tools: `publish/README` is the docstring of `publish/publish.py`; token in `secrets/` (git-ignored).
