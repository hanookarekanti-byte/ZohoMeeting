# First-minute diarization handoff

This package contains generated outputs and the code used to produce the first 60 seconds of the Zoho meeting analysis.

## Main results

- `diarization/diarization.json`: WhisperX transcription and word alignment with Pyannote audio speaker IDs. Speaker IDs are anonymous and are not joined to participant names.
- `diarization/speaker_timestamps.json`: fast PaddleOCR tile-name mapping for TalkNet speaking intervals.
- `output/timestamps/speaker_timestamps_named_0_60s.json` and `.csv`: sampled OCR name-mapping output for the first 60 seconds.
- `output/annotated_video/` and `output/previews/`: generated 60-second MP4s.
- `output/ocr_diagnostics/` and `output/identity_inspection/`: OCR crops and sampled annotated frames.

## Included code and inputs

The archive includes the diarization runner, fast name mapper, original name-identification script, video/frame inspection scripts, TalkNet prediction JSON, and timestamp inputs used by the mapping workflow.

## Excluded

Model weights and caches, `.env` files, virtual environments, and the original source recording are excluded. The MP4s in the archive are generated 60-second outputs. Re-running the analysis requires the source recording, compatible Python dependencies, model access/cache, and FFmpeg.
