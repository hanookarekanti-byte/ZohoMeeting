# Zoho hybrid recording pipeline

This is an isolated entrypoint for the Zoho-to-search workflow. It reuses the
existing Zoho inventory/download code, WhisperX, and the `webcamONOFF` runner.
It does not replace the legacy `main.py` pipeline.

Run one pending recording at a time:

```powershell
cd D:\BlockTxm_MultiMeeting
.\.venv\Scripts\python.exe -m zoho_hybrid_pipeline
```

Use `--limit 5`, `--limit all`, or `--recording-id <Zoho ID>` to control the
maximum number of candidates. Use `--exclude-recording-id <Zoho ID>` to skip a
recording that should not be retried; the flag may be repeated. A retry reuses
a verified downloaded video and completed WhisperX output, but always creates
a fresh hybrid run instead of reusing an incomplete hybrid result.

For staged validation, add `--diarization-only` to download and diarize the full
Zoho recording, then stop before webcam identity and embeddings. A successful
diarization-only run is cataloged as `diarization_ready` and will not be picked
up by later default runs.

For a fresh two-recording validation, use `--fresh-start`,
`--test-window-seconds 120`, and `--target-successes 2`. Fresh-start removes
old manifests, audio/transcripts, embeddings, window-test results, and the
catalog under this pipeline's `recordings/` directory, while preserving
verified Zoho `original.mp4` files. Copied local-test videos and their records
are removed. It does not clear pipeline logs or the hybrid runner's diagnostic
output. Candidates are processed shortest-to-longest;
each video completes the full-recording WhisperX diarization, selected-window
hybrid identity, clean JSON, and embeddings before the next video starts.
Recordings with no speech or no diarized speakers are skipped and do not count
toward the two successful results.
Each recording also gets a `recording_details.json` containing its Zoho ID,
title, inventory duration, video path and size, plus selected non-secret
inventory fields.

The hybrid and embeddings use the most speech-dense two-minute interval from
the full WhisperX diarization. Window outputs are stored under that recording's
`window_tests/` directory, separately from full-video results. A persistent
network or retryable HTTP error waits with exponential backoff (up to five
minutes between attempts; a server-provided `Retry-After` delay is honored) and
keeps retrying automatically; no manual restart or Ctrl+C is required. Ctrl+C
can still be used to intentionally interrupt a run. If interrupted, rerun
without `--fresh-start` so an incomplete `.part` download can resume; previously
completed recordings count toward the requested success total:

Zoho video downloads use a validated urllib byte-range transport with bounded
retries and progressively smaller ranges. A download failure is deferred while
the pipeline processes the other selected recordings, then retried once after
the first queue pass. If it still fails, the pipeline reports the recording ID,
error, output directory, manifest, and log; the recording remains eligible for
a later run. This prevents a persistently failing gateway response from
blocking the rest of the batch. Valid partial downloads are resumed during the
retry pass or on a later invocation.

```powershell
.\.venv\Scripts\python.exe -m zoho_hybrid_pipeline `
  --fresh-start `
  --limit all `
  --target-successes 2 `
  --test-window-seconds 120
```

After confirming both window tests, a full-video run can be performed for a
specific Zoho ID by omitting `--test-window-seconds`:

```powershell
.\.venv\Scripts\python.exe -m zoho_hybrid_pipeline `
  --recording-id <Zoho ID>
```

The full-video run reuses the downloaded MP4 and completed WhisperX transcript.
Recordings that contain no speech or no diarized speaker IDs still skip hybrid
identity and embedding generation.

For a fresh local test without Zoho API access, pass a short MP4:

```powershell
.\.venv\Scripts\python.exe -m zoho_hybrid_pipeline `
  --video .\Zoho_ASD_Test\webcamONOFF\output\clips\validation_meeting_2min_20261208_0943_window.mp4
```

The local video is copied into a new pipeline recording directory. Legacy
recording folders are not used as sources. A completed recording is skipped
only when its artifacts in this pipeline are present and contain no
`speaker_id` fields.

Per-recording manifests and search artifacts are written beneath the configured
`DATA_DIR` in `zoho_hybrid_pipeline/recordings/<recording-id>/`. The hybrid
runner's diagnostic evidence remains in a short, unique directory beneath
`Zoho_ASD_Test/webcamONOFF/output/`.

Each CLI run now writes a timestamped log under
`zoho_hybrid_pipeline/logs/`. It tees pipeline output and streamed WhisperX and
hybrid subprocess output to the console and log file. Per-recording manifests
also record stage durations, artifact paths, download size, and the log path.
Authentication tokens and client secrets are not logged.

Recordings with no audio stream, audio below the existing signal threshold, or
a WhisperX no-speech result are marked skipped and are not sent to identity
processing or embedding generation. A WhisperX transcript with no diarized
speaker IDs is also marked `skipped_no_speakers`; it is not sent to the hybrid
identity stage or indexed.

The final named JSON and searchable passage/embedding metadata omit speaker IDs.
The final `speaker_name` is a string for one resolved name, a list when
webcam-off can provide multiple on-mic candidates, or an empty list when that
fallback found no named unmuted participant. Searchable passage text labels
multiple candidates as `Possible speakers (name 1, name 2)` and uses `Unknown`
when no name is available; passage metadata includes the candidate names.
Names from automated visual/OCR evidence are not human-verified identities.
