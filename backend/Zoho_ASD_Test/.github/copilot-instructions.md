- Just use the Zoho_ASD_Test directory. Do not create any other directories or files outside of it.
- Use the provided virtual environments for dependencies. Do not install any packages globally.

Project: Zoho_ASD_Test. Pipeline entry point:
.\.venv-talknet\Scripts\python.exe .\main.py --video "<path to mp4>" --output-dir ".\diarization\test_run_1"
Flow: video -> audio -> WhisperX/pyannote diarization.json -> speech windows -> TalkNet raw-score ranking -> timestamped track/tile/OCR mapping -> conservative webcam/mic candidates -> final JSON.
Rules:
- Always pass the source video explicitly. Use a new, empty output directory inside Zoho_ASD_Test when isolating a test recording; never overwrite existing outputs.
- Assign a webcam-ON name only from timestamp-aligned positive TalkNet raw scores, exact face-track/tile/name mapping, and validated live-camera motion evidence. Compare competing faces only within the same timestamp.
- Microphone or webcam-OFF state is candidate evidence only. Do not promote it to a confirmed name or verified voice profile. Unresolved final names must be ["Unknown"].
- Do not use hardcoded participant names or corrections. Participant names must come from the recording's OCR/tile evidence or explicit user confirmation.
- Windows, offline. Use the provided .venv-talknet environment; do not install packages globally.
- Reuse existing code (PaddleOCR logic in run_fast_paddle_names.py, build_speech_windows in run_talknet_speech_windows.py, time_format.py). Do not rewrite working parts.
- Every new function has a unit test in tests/. Run python -m unittest discover -s tests -v before finishing.
- Final timestamps are numeric source seconds and retain source precision/text. Final JSON has only start, end, speaker_name (a nonempty list), and text.
- Keep intermediate evidence out of the final JSON. Stages are resumable and cache reuse must validate recording provenance.
- Report changed files and run commands at the end.