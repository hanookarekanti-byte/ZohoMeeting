# Webcam-off speaker identification

The runner reads the existing WhisperX/Pyannote JSON and the meeting video.
It does not run diarization, TalkNet, voice embeddings, or enrollment.

From the repository root, run the full video with the default input and
diarization:

```powershell
python Zoho_ASD_Test\webcamoff\run_webcamoff.py
```

Optional `--video` and `--diarization` arguments select other files. Without
time arguments, the runner processes from the beginning through the last video
frame. `--start` and `--end` are seconds; if only one is supplied, the other
defaults to the corresponding video boundary. Segments overlapping the window
are returned with their original timestamps. For example, from the `webcamoff`
folder:

```powershell
python .\run_webcamoff.py --video .\input\meeting.mp4 --diarization .\final\final_diarization.json --start 179 --end 299
```

## Experimental faster runner

The original runner remains unchanged. To test the separate experimental
runner, use:

```powershell
python .\run_webcamoff_optimized.py --start 179 --end 299
```

It still checks microphone state on the original 0.5-second samples. It
refreshes PaddleOCR at least every five seconds. Earlier refreshes require a
change across most detected participant-name regions, so video noise in one
small label does not trigger a full OCR pass on every sample. The five-second
periodic refresh remains the fallback for a single changing label. Its
checkpoint and results are kept in `output\speaker_identification_optimized`,
separate from the original runner's output. Compare the experimental result
and diagnostics with the original before using it for a full meeting; the
periodic layout check is a bounded compromise, not a guarantee of zero-latency
OCR on every layout change. Caption-like OCR labels prefixed with `@` or
ending in `says` are excluded and listed in `rejected_participant_labels` in
diagnostics. When OCR detects a screen-sharing banner or a screen-share layout,
participant candidates are limited to the meeting sidebar; shared-page text
remains available in the raw OCR diagnostics but is not treated as a
participant name.
If interrupted, rerunning the same command validates the saved checkpoint and
starts at the first missing sample instead of replaying the cached prefix.
The default OCR model is `medium`. PaddleOCR 3.x users can try
`--ocr-model-size small` to reduce OCR time; this model is experimental and
may miss or misread small participant labels. Model-size settings are stored
in the checkpoint configuration, so results from different models are not
mixed. Use a separate output directory when comparing models:

```powershell
python .\run_webcamoff_optimized.py --start 179 --end 779 --ocr-model-size small --output-dir .\output\speaker_identification_10min_small_test
```

### NVIDIA GPU environment (Windows)

The optimized runner selects GPU 0 when PaddlePaddle has CUDA support and a
GPU is available; otherwise it reports that OCR is running on the CPU. To
keep the current environment untouched, create a separate environment in
this folder and install the CUDA 11.8 Windows wheel:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-contrib-python==4.10.0.84 paddleocr==3.7.0
.\.venv\Scripts\python.exe -m pip install paddlepaddle-gpu==3.2.2 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/
.\.venv\Scripts\python.exe -c "import paddle; print('CUDA:', paddle.device.is_compiled_with_cuda()); print('GPU count:', paddle.device.cuda.device_count())"
```

Only run the video with this environment if the check reports CUDA as `True`
and at least one GPU. The runner prints which device it selected at startup.
For an isolated 10-minute validation, use a fresh output directory:

```powershell
.\.venv\Scripts\python.exe .\run_webcamoff_optimized.py --start 179 --end 779 --output-dir .\output\speaker_identification_10min_gpu_test
```

The supplied final diarization starts at 179.32 seconds; a 0-120 second
window contains no speech segments. The runner reports the diarization file's
available time range when a requested window does not overlap any turns.

The JSON result and its audit diagnostics are written under
`webcamoff\output\speaker_identification`. Frame sampling is limited to
speech-turn time ranges. Unreadable frames and missing dependencies fail
explicitly; intermediate outputs are not deleted.
Compatible checkpoints reuse saved OCR observations while re-reading video
frames to refresh mic-state and tile-layout evidence. A checkpoint from an
older analysis version is rejected so changed participant filtering is applied
to fresh OCR observations. Progress is printed during frame processing.

Keep the Python environment and OCR model files inside this folder:

```powershell
py -3.11 -m venv Zoho_ASD_Test\webcamoff\.venv
Zoho_ASD_Test\webcamoff\.venv\Scripts\python.exe -m pip install -r Zoho_ASD_Test\webcamoff\requirements.txt
Zoho_ASD_Test\webcamoff\.venv\Scripts\python.exe Zoho_ASD_Test\webcamoff\run_webcamoff.py --start 120 --end 180
```

Replace `3.11` with an installed Python release supported by PaddlePaddle and
PaddleOCR if needed. The runner supports PaddleOCR 2.x and 3.x APIs. Mic icon
recognition is intentionally conservative: a crossed microphone glyph is
muted, and a microphone glyph without a mute slash is unmuted. In the
participant UI, a camera-off glyph without a microphone glyph is treated as
unmuted; ambiguous slash-only or missing icons remain unknown. PaddleOCR text
must score at least 0.90 to be considered. PaddleOCR 2.x
uses the local model paths under
`webcamoff\models`; PaddleOCR 3.x uses its default PaddleX model cache.
When multiple confidently unmuted participants remain, a clearly prominent
participant tile may break that tie. If no single participant is resolved,
the result keeps the names with confidently unmuted microphones as a fallback
list; this indicates possible active speakers, not that every listed person
was speaking. A participant observed both muted and unmuted in one turn is
excluded from that turn's candidates. The weak visual cue never overrides a
muted/unknown microphone state or a clean mic anchor; its evidence and reason
are recorded in diagnostics. TalkNet and voice embeddings are not used.
