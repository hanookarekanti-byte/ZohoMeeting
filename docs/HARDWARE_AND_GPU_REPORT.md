# ZohoMeetingIQ Hardware and GPU Compatibility Report

## Scope and status

This report records measurements from the current Windows workspace and two
real identity post-processing runs on paired MP4s and diarized transcripts.
The existing speech pipeline had already completed for both recordings. This
is not a benchmark of Ollama inference or full-application throughput. No
backend/frontend server was started, and no large active-speaker model was
downloaded or loaded.

## Measured environment

| Component | Observed value |
|---|---|
| OS | Windows 11 Home Single Language |
| Python | 3.11.9, 64-bit, project `.venv` |
| CPU | Intel Core i5-1240P, 12 cores / 16 logical processors |
| OS-visible memory | 8,086,008 KiB total (about 7.71 GiB); free memory varied by workload |
| GPU | NVIDIA GeForce GTX 1650, 4,096 MiB VRAM |
| NVIDIA driver | 621.14 |
| PyTorch | 2.8.0+cu128; CUDA build 12.8 |
| CUDA runtime test | `torch.cuda.is_available()` was true; a 512x512 CUDA matrix multiplication returned finite results |
| Matrix-test allocation | 10,616,832 bytes reported allocated by PyTorch |
| FFmpeg / FFprobe | 9.0.2; found through `project_config`, not the regular `PATH` |
| PyAV | 18.1.0; successfully decoded sampled frames from all nine retained MP4 files |
| OpenCV | 4.13.0; CPU-only use in the identity pipeline |
| Tesseract Python wrapper | pytesseract 0.3.13 |
| Tesseract executable | Verified at `C:\Program Files\Tesseract-OCR\tesseract.exe`, version 5.4.0.20240606 |
| Tesseract language data | `eng` and `osd` listed successfully |
| CUDA compiler (`nvcc`) | Not installed/on `PATH`; this did not prevent the PyTorch CUDA smoke test |

The measured CPU and OS-visible memory differ from the stated laptop
specification (i5-12450H / 16 GB). This process could see an i5-1240P and about
7.71 GiB of RAM; available memory varied between measurements.

## Device selection by component

| Component | Device and observed behavior |
|---|---|
| WhisperX transcription | Ran on CUDA with `float16`, batch size 1, and 300-second chunks on the supplied recording; completed successfully. |
| Pyannote diarization | Ran on CUDA on the supplied recording and completed successfully. |
| Sentence-transformer embeddings | The existing `all-MiniLM-L6-v2` model rebuilt 63 and 54 real transcript passages on CUDA; both vector matrices were finite, float32, normalized, and 384-dimensional. |
| Speaker-identity Torch path | CUDA availability probe only; 8,765,440 bytes allocated. No active-speaker model inference was run; `torch_device=cuda:0` is not evidence that identity inference ran on the GPU. |
| YuNet face localization | OpenCV CPU; SHA-256-verified 232,589-byte ONNX model. It localizes faces and five points only; it is not face recognition. |
| Video decoding and timing | PyAV and FFprobe on CPU; 209 and 189 frames decoded from the two real recordings. Both stream offsets were 0 seconds and duration deltas were about -20 ms. |
| Optical-flow candidate evidence | OpenCV on CPU; 7 and 13 mouth-region observations. The heuristic is not calibrated and cannot verify a speaker. |
| Participant-label/UI analysis | Tesseract 5.4.0.20240606, `eng`/`osd`, OpenCV UI icon templates, and tile geometry on CPU; 5,542/10,719 OCR associations and 4,265/7,953 UI tile observations. Microphone and camera state are diagnostic only and never establish speaking identity. |
| FAISS / NumPy / BM25 | Existing retrieval configuration; not used by identity analysis. |
| Ollama | Independent local service; not started or benchmarked. |

During the current identity runs, peak process working sets were
1,546,317,824 bytes (about 1.44 GiB) and 1,387,233,280 bytes (about 1.29 GiB).
These measurements include Python and loaded libraries; they are not a
full-meeting active-speaker-model memory estimate. The identity pipeline's
CUDA probe reported 8,765,440 bytes allocated. OpenCV, PyAV, YuNet, and
Tesseract processing stayed on CPU; no identity model performed GPU
inference.

The earlier WhisperX/Pyannote run produced 249 turns, 4,456 aligned words,
and 561 diarization segments. The second transcript contains 211 turns and
3,983 aligned words. The existing speech pipeline reported successful CUDA
inference; observed GPU use peaked around 2.8 GiB of the GTX 1650's 4 GiB.
The transcript embedding validation produced 63 vectors with 384 dimensions
on CUDA. These checks demonstrate compatibility for these inputs, not
guaranteed headroom for every model, meeting, or concurrent process.

## Dependencies and compatibility findings

The added Python packages are pinned in `requirements.txt`:

- `av==18.1.0`
- `opencv-python-headless==4.13.0.92`
- `pytesseract==0.3.13`
- `python-multipart==0.0.34` for the local-video upload API

`pip check` reported no broken requirements. Import analysis found no
unresolved Python modules in the project workspace. Tesseract itself is a
separate native application and is not installed by `pytesseract`.

The installed `torchcodec==0.7.0` could not load its native library in this
environment. Its error states that it supports FFmpeg versions 4 through 7,
while the discovered FFmpeg is 9.0.2; it also reports a possible PyTorch
compatibility issue. The identity pipeline avoids TorchCodec and uses PyAV.
Any active application path that directly requires TorchCodec needs separate
compatibility testing before relying on it.

`mediapipe==0.10.35` was evaluated with pip's dry-run resolver only and was not
installed. It would add an OpenCV-contrib 5.1 wheel alongside/replacing the
current headless OpenCV package; it was not needed for this conservative
implementation. YOLO, ByteTrack, TalkNet, SyncNet, face-recognition packages,
and large additional models were not installed.

The YuNet model used for the real-recording identity run is 232,589 bytes,
with SHA-256
`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`. It was
used from a temporary validation copy and is now available in the standard
user cache at
`C:\Users\ACER\.cache\zohomeetingiq\speaker_identity\face_detection_yunet_2023mar.onnx`.
The cached hash was verified against the pinned checksum. No large model was
downloaded or added to the cache.

## Operational guidance

1. Tesseract 5.4.0.20240606 and `eng`/`osd` are now installed. To make
   discovery independent of shell `PATH` refreshes, set
   `ZOHOMEETINGIQ_TESSERACT_CMD` to the verified executable path.
2. Keep the existing CPU fallback paths enabled; the observed free RAM was
   limited and the GPU has 4 GiB VRAM.
3. Before production transcription, verify TorchCodec usage and the existing
   FFmpeg 9 setup together. The identity frame decoder itself passed against
   the installed PyAV/FFprobe stack.
4. The existing embedding model ran on the real transcript. Ollama was not
   started or benchmarked, and the result is not a full-app throughput test.
5. Continue to defer TalkNet/SyncNet installation. The existing recording
   exposes Zoho's green audio-activity indicator in some frames, so the
   application now uses that first-party UI signal when visible; an external
   active-speaker model still needs a suitable video interval,
   version-pinned environment, and manually labeled validation set.
   TalkNet and SyncNet remain uninstalled.

The prior UI pass detected Zoho's green speaking bars in five sampled frames
of the second recording. Two samples fell within one non-overlapping turn and
the previous matcher marked `SPEAKER_04` as Benjamin Piscoya. The corrected
policy counts those samples as one event, so that legacy UI mapping does not
pass the current two-distinct-turn gate. Existing media, transcripts,
passages, and embeddings were not rewritten; the corrected code has not been
rerun on either MP4. The first historical run had zero active-indicator
observations. These are processing observations, not accuracy measurements.

An open microphone is not evidence that its owner is speaking. Camera-off
participants cannot be identified from a mixed audio track alone without
independent evidence such as a synchronized active-speaker indicator, a
trusted mapping, or human confirmation. OCR text alone is not identity proof.
TalkNet has not been installed or benchmarked; its expected memory and runtime
on the GTX 1650 remain unknown. The earlier nine-video exploratory sweep ran
before Tesseract was installed and remains non-validation.
