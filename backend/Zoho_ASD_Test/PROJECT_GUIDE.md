# Zoho ASD project guide

## What the project does

This experiment takes a meeting video and builds a transcript with speaker
timestamps and possible participant names. It combines audio diarization,
TalkNet active-speaker tracks, participant-tile OCR, and webcam-off
microphone/camera state evidence. A mic that is on is candidate evidence, not
proof that its owner spoke; conflicting or weak identity evidence must remain
unresolved.

## Pipeline from input video to final JSON

1. **Entry point — `main.py`.** Validates the video and requested duration,
   then reuses diarization only when the cached source path, duration, file
   size, and modification time match. With `--recompute-diarization`, it
   extracts audio and runs WhisperX/Pyannote. Each source gets an isolated run
   directory; an explicitly supplied output directory must be new or empty
   and remain inside this project.
2. **Audio diarization.** WhisperX transcribes and aligns words; Pyannote
   assigns audio-only `speaker_id` clusters. The diarization JSON contains
   turns, word times, text, and anonymous speaker IDs. These IDs are not names
   and are not TalkNet face-track IDs.
3. **Speech windows and active-speaker detection.**
   `run_talknet_speech_windows.py` derives short video windows from aligned
   word times, adds context, and runs TalkNet/S3FD only in those windows. Its
   predictions include timestamped face boxes, track IDs, raw TalkNet scores,
   and speaking decisions.
4. **Camera-on name mapping.** `run_fast_paddle_names.py` associates a
   face track with a participant-tile label read by PaddleOCR at the matching
   timestamp. Raw scores are compared only among faces observed together; a
   missing score, unmapped face, tie, or insufficient speech-aligned evidence
   does not confirm a visual name. Camera-on confirmation also requires
   validated live-camera motion evidence. These visual tracks are not audio
   speaker IDs. The mapper reuses OCR labels from a recent layout sample only
   when the current detected tile box still matches; otherwise it OCRs the
   current frame. It reports frame-mapping progress every 1,000 TalkNet frames.
   PaddleOCR on CPU remains the default. The optional
   `--ocr-engine easyocr` backend requires CUDA-enabled PyTorch and uses the
   GPU. EasyOCR names remain candidate-only unless an explicitly validated
   `--easyocr-min-confidence` is supplied; PaddleOCR's cutoff must not be
   reused for EasyOCR. The first EasyOCR run downloads its English models.
   `main.py` accepts both OCR options, but no EasyOCR confidence cutoff has
   been validated for these meeting labels.
5. **Webcam-off state mapping.** `mic_state_detector.py` samples the meeting
   layout during speech windows, reads participant labels with Tesseract, and
   detects microphone/camera icons. It writes a timeline of tile states.
   `run_webcam_off_names.py` overlaps those states with diarized speech and
   retains webcam-off microphone candidates as intermediate evidence only.
   They do not become confirmed speaker names or verified voice identities.
   Optional voice-profile matches use verified profiles. `--voice-match-only`
   is read-only and mutually exclusive with `--voice-identity`; webcam-off
   candidates cannot create or promote verified identities.
6. **Final projection.** `main.py` projects the internal evidence to the
   JSON shape containing exactly `start`, `end`, `speaker_name`, and `text`.
   Times are finite numeric source seconds and retain source precision.
   `speaker_name` is always a nonempty one-item list; unresolved names are
   `["Unknown"]`. The final file omits `speaker_id`; use internal evidence
   when tracing a turn back to its diarization ID.

To project an existing internal named-segments JSON to the final schema
without running inference, provide a different output filename:

```powershell
.\.venv-talknet\Scripts\python.exe .\main.py `
  --project-named-segments-json ".\diarization\existing_run\diarization_named_with_evidence.json" `
  --output-json ".\diarization\existing_run\diarization_named_projected_new.json"
```

## File-by-file purpose

### Main scripts at the project root

- `main.py` — current end-to-end CLI, orchestration, caching, and final JSON
  projection.
- `run_talknet_10min.py` — standalone 0–600 second TalkNet/S3FD experiment;
  not the speech-window entry point used by `main.py`.
- `extract_speaker_timestamps.py` — groups saved frame-level TalkNet speaking
  predictions into continuous per-track intervals and writes JSON/CSV.
- `identify_speaker_names.py` — PaddleOCR, tile detection, label cropping,
  name validation, and TalkNet-face-to-tile mapping helpers used by the fast
  mapper.
- `identify_speaker_names_tesseract_backup.py` — alternate Tesseract-based
  name-mapping experiment; not called by the current `main.py` path.
- `speaker_first_chronological.py` — standalone speaker-first/Tesseract
  mapping experiment for chronological active-face samples.
- `create_annotated_video.py` — creates a short visual preview with saved
  TalkNet face boxes, track IDs, and speaking scores.
- `talknet_face_box_check.py` — visual QA preview using existing TalkNet
  predictions; it does not run TalkNet or face detection.
- `inspect_participant_tiles.py` — exports selected meeting frames with face
  boxes/track IDs for manual inspection.

### `diarization/` modules

- `run_talknet_speech_windows.py` — builds word-aligned speech windows, runs
  TalkNet/S3FD on them, resumes completed windows, and saves predictions plus
  raw visual intervals.
- `run_fast_paddle_names.py` — current camera-on tile-label mapper; samples
  gallery layouts, maps active face tracks to PaddleOCR names, and safely
  handles screen-share PIP layouts.
- `mic_state_detector.py` — Tesseract participant-label reading, tile/layout
  detection, mic/camera icon classification, confidence checks, and
  speech-window state timeline generation.
- `run_webcam_off_names.py` — joins diarization turns with mic-state timelines,
  camera-on visual intervals, and optional confirmed local voice profiles;
  writes named segments and mapping evidence.
- `voice_identity.py` — local voice-embedding extraction, matching, and
  profile storage helpers. It is optional and does not upload voice data.
- `tesseract_frame_ocr.py` — Tesseract executable resolution and TSV OCR
  parsing utilities used by the state detector.
- `time_format.py` — shared seconds-to-`HH:MM:SS.mmm` formatter.
- `merge_named_diarization.py` — earlier interval-overlap merger retained for
  compatibility/experiments; the current main pipeline uses its own
  evidence-aware projection.
- `run_60s_analysis.py` — standalone first-minute diarization/name-analysis
  workflow.
- `dump_tile_strips.py` — saves participant-label strips and per-tile motion
  diagnostics for selected video times.

### `tests/` modules

- `test_main_pipeline.py` — final JSON schema, identity precedence, candidate
  filtering, and projection behavior.
- `test_webcam_off_speaker_mapping.py` — speech-to-tile overlap, mic-state
  eligibility, same-ID mapping, and conflict handling.
- `test_mic_state_detector.py` — tile detection, OCR label handling, icon
  matching, state confidence, and layout changes.
- `test_fast_paddle_mapping.py` — gallery/PIP selection, OCR name handling,
  and visual interval mapping.
- `test_identify_speaker_names.py` — OCR label validation and ambiguity tests.
- `test_named_diarization_merge.py` — legacy named-diarization merger tests.
- `test_speech_window_selection.py` — word-time speech-window selection and
  padding/merge behavior.
- `test_tesseract_frame_ocr.py` — Tesseract TSV parsing and OCR utility tests.
- `test_time_format.py` — timestamp formatting edge cases.
- `test_voice_identity.py` — voice-profile storage, embedding quality, and
  matching behavior.
- `test_dump_tile_strips.py` — tile-strip export and motion diagnostic tests.

### Documentation and project notes

- `PACKAGE_README.md` — project setup, pipeline notes, and output behavior.
- `SHARE_PACKAGE_README.md` — older first-minute handoff notes; not the latest
  end-to-end guide.
- `.github/copilot-instructions.md` — workspace-specific development
  constraints; not needed to execute the pipeline.
- `NeededTasks.txt` — project requirements and identity-decision rules; not
  executable code.

## Generated diagnostics and privacy

Per-run diagnostics under `diarization/` are tied to individual meeting
recordings. They can contain source paths, timestamps, participant labels,
OCR evidence, and derived identity candidates. Treat them as local test data,
not source documentation; do not add them to a shared source snapshot unless
the recording owner has explicitly approved the specific artifacts for sharing.

## Latest outputs in this share package

- `diarization/debug_06m50_webcam_off_ocr_fix/` — targeted 06:50 transcript,
  final projection, internal evidence, mapping evidence, and the tagged
  mic-state timeline.
- `diarization/retest_10min_id_mapping_webcam_off/` — 600-second diarization,
  fresh mic-state timeline, internal named turns, aggregate mapping evidence,
  and final JSON for the webcam-off source.
- `diarization/retest_10min_id_mapping_webcam_on/` — 600-second diarization,
  internal named turns, mapping evidence, final JSON, copied state timeline,
  and `speaker_timestamps_pip_repair.json`. The PIP file contains the
  corrected camera-on intervals after six slide-text matches were refreshed
  with PaddleOCR on the active PIP tile.

These retests reused saved 600-second audio diarization. Webcam-off mic-state
sampling was freshly processed over 32 speech windows. Webcam-on reused the
cached TalkNet/OCR results and refreshed the affected PIP OCR intervals; the
full ten-minute TalkNet inference was not rerun.

These are historical cached outputs, not a fresh validation of the current
mapping rules. Older named JSONs may contain names inferred from webcam-off
state candidates; the current final projection does not promote those
candidates. Use internal evidence JSONs to distinguish candidate evidence from
confirmed identity, and generate a new isolated run to validate current code.

## Running and packaging

From `D:\BlockTxm_MultiMeeting\Zoho_ASD_Test`, the entry point is:

```powershell
.\.venv-talknet\Scripts\python.exe .\main.py `
  --video "D:\path\to\meeting.mp4" `
  --output-dir ".\diarization\new_test_run" `
  --duration-seconds 600
```

This command runs the pipeline and may run WhisperX/Pyannote and TalkNet when
matching caches are not available in that run directory. Do not execute it for
a cache-only check.

The default mapper uses CPU PaddleOCR. To collect GPU EasyOCR candidates, add
`--ocr-engine easyocr`; without a validated `--easyocr-min-confidence`, those
candidates are not confirmed names and final identities can remain
`["Unknown"]`. This option does not change WhisperX or TalkNet settings.

The source video, model/checkpoint files, Python environments, and cached
dependencies are intentionally not in the ZIP. A recipient needs compatible
local environments, model files, and their own video to rerun inference.
The ZIP contains source scripts, tests, documentation, and the selected latest
JSON outputs only; it excludes videos, models, virtual environments, old ZIP
archives, large historical caches, and generated preview media.

Offline test discovery from this project directory passes 148 tests with no
failures or errors:

```powershell
.\.venv-talknet\Scripts\python.exe -m unittest discover -s tests -v
```
