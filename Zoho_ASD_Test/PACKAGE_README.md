# Zoho ASD experiment

This folder is an isolated experiment for detecting active speakers in a meeting recording and associating detected faces with participant names shown in their video tiles. It does not modify the main project.

For the current end-to-end pipeline, file-by-file inventory, tagged 06:50
mic-state JSON, and the latest webcam-on/webcam-off retest outputs, see
[PROJECT_GUIDE.md](./PROJECT_GUIDE.md). The sample-output section below
describes earlier artifacts and is retained as historical context.

## Processing flow

1. `run_talknet_10min.py` runs TalkNet active-speaker detection and S3FD face detection on seconds 0-600 of the source recording. It records frame-level face boxes, track IDs, speaking decisions and scores.
2. `extract_speaker_timestamps.py` groups consecutive speaking detections into intervals. It joins detections across gaps of up to 0.3 seconds and drops intervals shorter than 0.4 seconds.
3. `identify_speaker_names.py` maps face boxes to tile labels with PaddleOCR. For a stable gallery, `diarization/run_fast_paddle_names.py` OCRs the tile labels from one reference frame, checks the grid at a second time, then maps TalkNet face coordinates to those tile labels. A screen-sized slide is not treated as a participant tile; the mapper uses a picture-in-picture tile only when exactly one active face is located there, otherwise the name stays unresolved.
   Webcam-on names require the existing speech-aligned visual evidence to be
   dominant and sufficiently covered by the diarized turn. Weak overlap, ties,
   or conflicting visual evidence stay unresolved and continue to the exact-
   interval webcam-off fallback.
   PaddleOCR on CPU is the default OCR backend. The optional
   `--ocr-engine easyocr` backend uses CUDA-enabled PyTorch; without an
   explicitly validated `--easyocr-min-confidence`, it records OCR candidates
   but leaves the intervals unresolved. Do not reuse PaddleOCR's confidence
   cutoff for EasyOCR. Install EasyOCR in `.venv-talknet` when needed:

   ```powershell
   .\.venv-talknet\Scripts\python.exe -m pip install easyocr
   ```

   EasyOCR downloads its English models on first use.
4. `inspect_participant_tiles.py` extracts sample frames with face boxes for visual inspection.
5. `create_annotated_video.py` makes an annotated video for the first 60 seconds. It shows TalkNet speaking status and track IDs, not the OCR-assigned names.

## First-minute diarization outputs

`diarization/run_60s_analysis.py` reuses the saved TalkNet detections, runs the reduced-call PaddleOCR name mapping, and performs audio-only WhisperX/Pyannote diarization on the first 60 seconds. It writes:

- `diarization/speaker_timestamps.json`: per-track intervals with a displayed name when OCR evidence is sufficient; otherwise they remain in `unresolved_intervals`.
- `diarization/diarization.json`: transcript turns and audio-only speaker clusters for the same clip.
- `diarization/diarization_named.json`: turn-level transcript with a participant name inferred independently for each turn from its aligned word timestamps and named TalkNet intervals.

Generate the named transcript from the two JSON files above:

```powershell
.\Zoho_ASD_Test\.venv-talknet\Scripts\python.exe .\Zoho_ASD_Test\diarization\merge_named_diarization.py
```

The merger selects the highest-overlap named visual candidate independently for each audio turn, so one Pyannote speaker ID can map to different visible names at different times. It measures overlap against aligned word times (excluding silent gaps) and, in aggressive mode, assigns the top candidate whenever its overlap is positive and greater than the next candidate. Exact ties and turns with no visual overlap remain `Unknown`. All rows include readable `start_time` and `end_time` values in `HH:MM:SS.mmm` format while retaining numeric `start` and `end` seconds for compatibility. Aggressive matching can assign incorrect names when evidence is weak; treat the result as a best-effort estimate and verify it against the video.

To re-merge the existing 10-minute JSON files without rerunning WhisperX, TalkNet, or OCR, run from the repository root:

```powershell
.\Zoho_ASD_Test\.venv-talknet\Scripts\python.exe .\Zoho_ASD_Test\diarization\merge_named_diarization.py `
  --diarization-json .\Zoho_ASD_Test\diarization\run_0_600s\diarization.json `
  --speaker-timestamps-json .\Zoho_ASD_Test\diarization\run_0_600s\speaker_timestamps.json `
  --output-json .\Zoho_ASD_Test\diarization\run_0_600s\diarization_named_aggressive.json
```

Run from the repository root with the project environment:

```powershell
.\.venv\Scripts\python.exe .\Zoho_ASD_Test\diarization\run_60s_analysis.py
```

The OCR step uses the `Zoho_ASD_Test\.venv-talknet` environment; WhisperX/Pyannote use the project `.venv`. The script uses local model caches in offline mode and does not upload the recording. The diarization speaker IDs are independent of TalkNet track IDs and are not participant names. The OCR confidence is a recognizer score, not a calibrated identity probability. If the gallery layout changes, the fast mapper stops rather than guessing.

## Speech-window pipeline

For a new analysis, `main.py` runs the stages in this order:

1. Reuse a matching diarization JSON when available, or extract audio and run
   WhisperX/Pyannote to create word-aligned turns and audio speaker IDs.
2. Use aligned word timestamps to build speech windows with configurable
   context padding.
3. Run TalkNet only on those video windows, then create raw speaking
   intervals.
4. OCR participant-tile labels with the fast PaddleOCR mapper and associate
   exact face tracks with those labels at matching timestamps. Raw TalkNet
   scores are compared only among faces observed together. Missing scores,
   ties, unmapped faces, and insufficient speech-aligned evidence do not
   confirm a visual identity; camera-on confirmation also requires validated
   live-camera motion evidence.
5. Sample mic/camera icon states during speech windows. Webcam-off microphone
   observations remain candidate evidence only. Optional voice identity may
   use verified profile matches; webcam-off candidates do not establish or
   enroll verified identities. `--voice-match-only` matches existing
   verified profiles read-only and cannot be combined with `--voice-identity`.
6. Write internal evidence and project the final turn JSON with `start`,
   `end`, `speaker_name`, and `text`. The internal evidence is needed to trace
   the final name back to an audio `speaker_id`.

Run from the `Zoho_ASD_Test` directory. `--video` is required. By default, the
pipeline processes the full source video. Pass `--duration-seconds` to process
only that many seconds from the beginning. An explicit output directory must
be a new or empty directory inside this project:

```powershell
.\.venv-talknet\Scripts\python.exe .\main.py `
  --video "D:\path\to\meeting.mp4" `
  --output-dir ".\diarization\new_test_run" `
  --duration-seconds 1200
```

By default, the pipeline writes outputs under a run directory whose name
includes the duration and a hash of the resolved source-video path.
TalkNet stores completed speech windows separately and reuses them after an
interrupted run with the same video, diarization, and settings. The TalkNet
runner uses disk-backed frame extraction to avoid holding long windows in RAM,
fast-seeks to each window, avoids repeated full-video frame counting, and
generates per-face audio clips directly from the decoded audio rather than
launching additional FFmpeg mux jobs. Repeated TalkNet evaluation durations
are computed once while retaining the original ensemble weighting. Face
detection runs every other 25-fps TalkNet frame by default, with interpolated
boxes between detections; use
`--face-detection-stride 1` for maximum temporal detail at a higher runtime.
The TalkNet windows include 0.6 seconds of
context and merge word gaps up to 0.8 seconds by default; both values can be
changed with command-line options. Because only transcribed word timings guide
TalkNet, speech omitted by transcription may not get a visual speaker
interval. The final audio-to-name mapping is evidence-based and may remain
`Unknown` when the overlap is ambiguous; it is not a guarantee of perfect
identity.

On retry, `main.py` reuses diarization only when the source path, duration,
file size, and modification time match. A fresh explicit output directory has
no prior diarization to reuse, so it may run WhisperX/Pyannote.

Intermediate evidence JSON keeps numeric seconds for calculations and may
include readable companion timestamps. The final named JSON preserves numeric
source seconds and their precision.

The final `diarization_named.json` contains exactly four fields per turn:
numeric finite `start` and `end` seconds, a nonempty `speaker_name` list, and
the original transcript `text`. Source timestamps retain their precision.
Confirmed camera-on TalkNet identities and verified voice-profile matches may
be named. Webcam-off mic candidates, weak or ambiguous visual evidence, and
unresolved turns are represented as `["Unknown"]`.
Webcam-off candidate evidence is retained in the internal mapping output and
does not establish a final participant name, even when only one candidate is
present. A microphone state by itself is not proof that its participant spoke.
Weak or conflicting webcam-on evidence also remains unresolved. Candidate and
diagnostic fields are kept out of the final JSON.

To project a cached internal named-segments JSON without running inference,
use `--project-named-segments-json` with a different, new `--output-json` path.
The pipeline uses the project `.venv-talknet` environment for its stages. It
does not run the standalone ten-minute TalkNet script.

## Included sample outputs

- `output/predictions/talknet_predictions_0_600s.json`: frame-level TalkNet and face-detection results used by the timestamp scripts.
- `output/predictions/talknet_track_summary_0_600s.json`: per-track speaking-frame counts and score summaries.
- `output/timestamps/speaker_timestamps_0_600s.json` and `.csv`: speaking intervals before name mapping.
- `output/timestamps/speaker_timestamps_named_0_600s.json` and `.csv`: the latest name-mapped intervals. There are 281 intervals; 176 have a name and 105 are `Unknown`. These results are not fully manually verified; identity confidence is a heuristic, not a probability.
- `output/identity_inspection/frame_05s.jpg`, `frame_15s.jpg`, and `frame_30s.jpg`: selected frames showing the tiles, names, face boxes and speaking detections.

## Running it

The scripts use paths configured for the original Windows workspace. The source recording is not included. The model weights, Python virtual environment, temporary TalkNet work files, frame-level CSV, and generated video files are also omitted from the ZIP to keep it small.

- To rerun TalkNet, provide the source video, NVIDIA CUDA/PyTorch setup, TalkNet/S3FD code and their checkpoint files, then update the configured paths if needed.
- To rerun timestamp extraction or name mapping, provide the corresponding TalkNet prediction JSON and source video. The fast mapper requires the TalkNet environment with OpenCV, NumPy and PaddleOCR.
- To rerun first-minute diarization, use the project environment with WhisperX/Pyannote and the cached models described above.
- Focused name-mapping tests can be run from this directory with `python -m unittest discover -s tests -v`.

The ZIP is a compact code-and-results sample, not a standalone runnable model package.
