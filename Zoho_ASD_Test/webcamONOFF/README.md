# Hybrid webcam-on/webcam-off pipeline

Pass one meeting video to this runner. It generates audio diarization once,
then runs TalkNetUse first for webcam-on speaker-to-face and participant-name
evidence. The webcam-off runner is invoked only when TalkNet leaves turns
unresolved, and it samples only those speech intervals for microphone/tile
evidence. You do not need to choose a camera mode for the whole video.

The hybrid TalkNet path skips TalkNetUse's standalone face-detection and
tracking stages because TalkNet inference performs its own detection and
tracking; those standalone stage outputs are not used in the hybrid identity
result. Long-video TalkNet crop generation reuses each decoded frame across
face tracks without changing the model, detection stride, or inference order.

From `Zoho_ASD_Test`:

```powershell
.\.venv-talknet\Scripts\python.exe .\webcamONOFF\run_pipeline.py `
  --video ".\webcamONOFF\input\meeting3.mp4" `
  --duration-seconds 120
```

The final JSON is written to
`webcamONOFF\output\<video>_<run-time>\diarization_named.json`. Intermediate
diarization, webcam-off observations, TalkNet evidence, and merge evidence are
kept in that run directory. The source folders are used as-is; this runner
does not write into `TalkNetUse` or `webcamoff`. PaddleOCR uses the standard
per-user `~/.paddlex` cache so cached OCR models can be reused between runs.
Each run also writes a complete `run.log` and a structured `run_summary.json`
in the run directory. The summary includes stage durations and artifact paths.

The final JSON keeps the schema `start`, `end`, `speaker_name`, and `text`;
`speaker_name` is a list of names. TalkNetUse takes precedence when it supplies
a name. A complete OCR name can also resolve a speaker when it belongs to that
speaker's selected TalkNet track and its OCR confidence is at least 0.9;
partial labels are not expanded or guessed.

For unresolved turns, webcam-off fallback preserves the supported list of
participants whose microphones are on instead of replacing multiple
candidates with `Unknown`. A single-name fallback is accepted only when that
participant is supported by at least two observations and at least half of
the observations, without conflicting mute evidence. Multiple fallback names
are kept turn-local when each has at least two supporting observations and no
conflicting or confidently muted state. If webcam-off finds no named unmuted
participant, the list is empty. For reproducibility, each default run gets a
new directory; an optional `--output-dir` must point to a new or empty
directory inside `webcamONOFF\output`.

Optional controls:

```powershell
--start-seconds 170 --duration-seconds 120
--diarization-json .\path\to\diarization.json
```

`--diarization-json` skips audio diarization and uses an existing JSON with
timed turns that include `start`, `end`, `speaker_id`, and `text`. Its
timestamps are interpreted against the original video; for a selected video
window, the runner clips and shifts them to the window. Without that option,
the runner generates the transcript from the video's audio. Windowed video
clips are written under `webcamONOFF\output\clips`; the original video is
unchanged, and output timestamps are relative to the selected clip.

The runner is also callable from Python and returns a result dictionary, so a
future backend can save the returned artifact paths and timings centrally:

```python
from pathlib import Path
from webcamONOFF.run_pipeline import run_pipeline

result = run_pipeline(
    video_path=Path(r"D:\path\to\meeting.mp4"),
    output_dir=Path(r"D:\path\to\webcamONOFF\output\meeting-run"),
    diarization_json_path=Path(r"D:\path\to\segments.json"),
)
```

```powershell
.\.venv-talknet\Scripts\python.exe .\webcamONOFF\run_pipeline.py `
  --video "D:\path\to\meeting.mp4" `
  --diarization-json "D:\path\to\diarization.json"

.\.venv-talknet\Scripts\python.exe .\webcamONOFF\run_pipeline.py `
  --video "D:\path\to\meeting.mp4" `
  --diarization-json "D:\path\to\diarization.json" `
  --start-seconds 170 `
  --duration-seconds 120

.\.venv-talknet\Scripts\python.exe .\webcamONOFF\run_pipeline.py `
  --video "D:\path\to\meeting.mp4"
```
