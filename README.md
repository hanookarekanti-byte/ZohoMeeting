# ZohoMeetingIQ Multi-Meeting Assistant

ZohoMeetingIQ processes Zoho recordings and local MP4 uploads into diarized,
speaker-labeled transcripts and searchable embeddings. Its global chat searches
all ready meetings, cites the meeting and timestamp behind each answer, and lets
you open a match for meeting-specific follow-up questions.

The application has three parts:

1. **Ingestion** — Zoho API downloads or local MP4 uploads, WhisperX
   transcription/diarization, the webcam-on/off hybrid stage, clean transcript
   creation, and embeddings.
2. **Backend** — FastAPI processing progress, meeting selection, single-meeting
   and cross-meeting hybrid retrieval, citations, and local Ollama answers.
3. **Frontend** — React/Vite video library, upload progress, global chat, and
   meeting-specific follow-up chat.

## Problem addressed

Meeting recordings are difficult to review when someone needs a specific
detail, decision, owner, or discussion point. Replaying a long recording and
manually searching for the relevant moment takes time, and information across
multiple meetings can be difficult to locate consistently.

This project processes configured meeting recordings into timestamped,
speaker-labeled transcripts and searchable passages. A user can select a
processed meeting, ask questions in natural language, and review related
transcript moments. The assistant also provides workflows for full-meeting
summaries, decisions, and action items. Semantic and keyword retrieval help
surface relevant passages, while displayed evidence references let users
check generated answers against the transcript.

The project is intended to make meeting information faster to find and review.
It supports human review; it does not replace the recording, transcript, or
the user's judgment.

## End-to-end workflow

The Zoho ingestion entry point and the UI's selected-Zoho workflow use the same
pipeline:

```text
Zoho/Brain API inventory and download
  -> FFmpeg audio extraction
  -> WhisperX transcription, alignment, and Pyannote diarization
  -> timestamped diarization JSON
  -> webcamONOFF visual/OCR evidence, using those diarization timestamps
  -> clean named transcript and searchable passages
  -> SentenceTransformer embeddings
  -> FastAPI retrieval (top passages + keyword/semantic ranking)
  -> Ollama answer generation with transcript citations
  -> React/Vite frontend
```

The full pipeline is implemented by `zoho_hybrid_pipeline/pipeline.py` and is
started with `python main.py`. Local MP4 uploads use the same processing stages
without the Zoho download step. The webcam-on/off code is required runtime
source even though its current folder is named `Zoho_ASD_Test`; only the
specific active runner, its dependencies, model source, and required tests
belong in a clean source release. Unrelated experiments, sample recordings,
outputs, local environments, and weights do not.

Speaker diarization IDs and TalkNet face-track IDs are different identifiers;
the hybrid stage matches them using timestamped evidence. Automatically
detected names remain evidence-based suggestions, not guaranteed verified
identities. Uncertain or conflicting results should remain `Unknown`.

## Repository and folder guide

| Path | Purpose and status |
|---|---|
| `main.py` | Root entry point for the complete Zoho-to-search hybrid pipeline. |
| `zoho_hybrid_pipeline/` | Zoho download, WhisperX diarization, webcam-on/off orchestration, transcript validation, passages, and indexing. |
| `auto_main.py` | Shared searchable-passage embedding helper and legacy ingestion utilities. |
| `fetch_meetings.py` | Zoho/Brain API authentication and recording inventory. |
| `whisperx_full_diarization/` | Active chunked audio transcription, alignment, and speaker diarization implementation. |
| `Zoho_ASD_Test/webcamONOFF/` | Active hybrid identity runner that consumes the WhisperX timestamped diarization file. |
| `Zoho_ASD_Test/TalkNetUse/` and `Zoho_ASD_Test/model/fast-asd/talknet/` | Runtime code used by the active hybrid runner; model weights are downloaded separately. |
| `Zoho_ASD_Test/webcamoff/` | Active OCR/microphone-state fallback for unresolved diarization turns. |
| `speaker_identification/` | Speaker identity confirmation and related API support. |
| `frontend/` | React/Vite user interface. |
| `scripts/download_zoho_recording.py` | Download helper used by the active Zoho ingestion pipeline. |
| `tests/` and `zoho_hybrid_pipeline/tests/` | Backend, ingestion, and active pipeline regression tests. |
| `docs/` | Setup, hardware, and speaker-identity documentation. |
| `data/` | Local recordings, transcripts, indexes, caches, and generated processing state; not source code. |
| `backups/`, `deliverables/`, `experiments/`, `videoExtraction/` | Archives or separate experiments; excluded from the clean application source release. |
| `.venv/`, `Zoho_ASD_Test/.venv-talknet/` | Local Python environments; recreate them rather than sharing them. |

Important root files include `app.py` (FastAPI API and retrieval), `project_config.py`
(local paths and runtime configuration), `requirements.txt` (root Python
dependencies), `.env.example` (credential placeholders), `README.md` (setup
and project vision), and `PROJECT_GUIDE.md` (detailed active-workflow file
reference).

## Model and external-tool guide

Models and weights are downloaded or supplied locally; they are not source
files and must not be committed with the project. The exact model configuration
used by each workflow is:

| Model/tool | Purpose | Workflow and setup notes |
|---|---|---|
| WhisperX ASR, default `base` | Converts meeting audio to words and timestamps. | Active pipeline; `whisperx_full_diarization/run_pipeline.py` accepts `--model` and `--language`. |
| WhisperX alignment model | Refines word-level timestamps for the detected/configured language. | Loaded by WhisperX; model choice depends on language and is cached locally. |
| Pyannote diarization pipeline | Groups speech into anonymous audio speaker IDs. | Loaded through WhisperX's `DiarizationPipeline`; requires a private Hugging Face token and access to the checkpoint selected by the installed WhisperX/Pyannote stack. The checkpoint name is not explicitly pinned in the root pipeline code. |
| `sentence-transformers/all-MiniLM-L6-v2` | Creates normalized 384-dimensional passage vectors for semantic retrieval. | Active ingestion; cached/downloaded by SentenceTransformers. |
| Ollama `qwen2.5:3b` | Generates chat answers, summaries, decisions, and action items from retrieved transcript context. | Active local backend; install and run Ollama separately. |
| OpenCV Zoo YuNet | Locates faces; it does not recognize a person's identity. | Optional root `speaker_identification/` stage; model is downloaded and checksum-verified by `python -m speaker_identification.download_yunet`. |
| TalkNet `pretrain_TalkSet.model` | Scores whether detected face tracks are active speakers. | Active webcam-on/off stage; the checkpoint is separate from source and TalkNet can use CPU when CUDA is unavailable or fails. |
| S3FD `sfd_face.pth` | Detects face boxes for TalkNet. | Active webcam-on/off stage; separate local checkpoint, not a participant-recognition model. |
| PaddleOCR | Reads names displayed in participant video tiles. | Active hybrid stage. OCR output is evidence, not proof of identity. |
| Tesseract 5 | Reads participant labels in the optional separate identity workflow. | Not required for the primary Zoho-to-chat hybrid pipeline. |
| FFmpeg / FFprobe | Extracts audio and reads/processes media streams. | External system tools, not machine-learning models; they must be on `PATH`. |

The hybrid stage uses a dedicated `.venv-talknet` environment by default. Its
interpreter is configurable with `ZOHOMEETINGIQ_TALKNET_PYTHON`; the optional
webcam-off subprocess uses that same interpreter unless
`ZOHOMEETINGIQ_WEBCAMOFF_PYTHON` is set. This avoids Windows-only paths and
avoids requiring a third Python environment. Install its Python dependencies
from `requirements-hybrid.txt` after installing the appropriate PyTorch and
PaddlePaddle builds for the operating system and GPU.

The hybrid runner is invoked by `zoho_hybrid_pipeline`; do not run the
experimental entry points for the normal application. Source recordings,
generated outputs, checkpoints, virtual environments, `.env`, and the legacy
`env` file are local-only. Keep only the active hybrid modules and their
required licensed model source in a source release; exclude unrelated
experiments and generated files.

## Current limitations

- Answer quality depends on audio quality, transcription accuracy, speaker
  diarization, retrieval, and the Ollama model. Generated answers can be
  incomplete or incorrect, so verify important details against the cited
  transcript moments.
- Speaker labels such as `SPEAKER_04` identify diarization clusters, not
  verified real-world identities. Names recognized in speech may also be
  transcribed incorrectly.
- Recordings without usable audio or detected speech cannot be processed into
  chat-ready meetings. The UI reports these recordings as unavailable.
- The application works on processed transcripts available in its local data
  directory. It does not search arbitrary recordings or guarantee that every
  meeting in the source system has been processed.
- Ollama, the backend, and the frontend are configured for local development.
  The current setup is a prototype, not a secured multi-user or public-hosting
  deployment.
- The ingestion flow removes temporary audio and intermediate files after
  successful processing. It retains `original.mp4` for optional identity
  analysis and later reprocessing.

## Requirements

- Windows 10/11, 64-bit
- Python 3.11 (recommended; the project dependencies were validated with 3.11)
- Node.js 20.19+ or 22.12+ and npm
- FFmpeg including `ffmpeg.exe` and `ffprobe.exe`, available on `PATH` or
  discoverable through `project_config`
- Tesseract 5 only if using the optional `speaker_identification/` workflow
- Ollama installed and running locally
- Organization-provided API/Auth0 credentials
- Hugging Face token with access to the diarization model used by WhisperX
- Internet access for API calls and first-time model/dependency downloads

Audio transcription, diarization, and embedding models are downloaded when
needed. They are not included in the source project.

## First-time setup

Open PowerShell in the project root:

```powershell
cd D:\BlockTxm_MultiMeeting
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel

# NVIDIA GPU (Windows): install matching CUDA-enabled PyTorch wheels first.
python -m pip install --force-reinstall torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple

# Install the rest of the project dependencies.
python -m pip install -r requirements.txt
```

Create the hybrid-stage environment as well. This runner uses Torch, TalkNet,
and PaddleOCR, and is intentionally isolated from the backend environment:

```powershell
py -3.11 -m venv .\Zoho_ASD_Test\.venv-talknet
$hybridPython = ".\Zoho_ASD_Test\.venv-talknet\Scripts\python.exe"
& $hybridPython -m pip install --upgrade pip setuptools wheel

# Example NVIDIA Windows install; use the build that matches the actual OS,
# NVIDIA driver, and CUDA support on the target machine.
& $hybridPython -m pip install --force-reinstall torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple

# The CPU PaddlePaddle package provides OCR fallback on any machine.
& $hybridPython -m pip install paddlepaddle==3.2.0
& $hybridPython -m pip install -r requirements-hybrid.txt
```

For a CPU-only computer, install CPU PyTorch in both environments before the
requirements files:

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
& $hybridPython -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

For an NVIDIA GPU, install the CUDA-enabled PyTorch wheels in both environments
that match the driver and operating system. The CUDA 12.8 command above is the
project's tested Windows example, not a universal command for every GPU or
Linux server. The PaddlePaddle CPU package keeps OCR available on all machines;
an optional PaddlePaddle GPU build must match the machine's supported CUDA
environment.

Download the TalkNet and S3FD checkpoints separately; do not commit them:

```powershell
python -m pip install gdown
$talknetDir = ".\Zoho_ASD_Test\model\fast-asd\talknet"
gdown --id 1J-PDWDAkYCdT8T2Nxn3Q_-iOHH_t-9YP -O "$talknetDir\pretrain_TalkSet.model"
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mango-public-models/sfd_face.pth" `
  -OutFile "$talknetDir\model\faceDetector\s3fd\sfd_face.pth"
```

Also accept the required WhisperX/Pyannote checkpoint terms and set `HF_TOKEN`
in `.env`. The first run downloads the WhisperX, alignment, OCR, and embedding
models into local caches.

If PowerShell blocks environment activation, either allow it for the current
terminal only or invoke the environment's Python directly:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

The dependency list includes PyTorch, WhisperX, pyannote, SentenceTransformers,
FastAPI, and BM25. Installation and the first model downloads can take time.
The CUDA command above is for NVIDIA GPUs on Windows and installs the CUDA 12.8
PyTorch build; a compatible NVIDIA driver is required. If CUDA is unavailable,
the application uses CPU. The CUDA-enabled PyTorch build can also run on CPU-only
machines; omit the CUDA command there and install the requirements directly.

Verify GPU availability before ingestion:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('PyTorch CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
```

`ZOHOMEETINGIQ_DEVICE=auto` prefers a usable CUDA device and retries supported
CUDA failures on CPU for WhisperX, embeddings, TalkNet, and PaddleOCR. Use
`ZOHOMEETINGIQ_DEVICE=cpu` in `.env` to force CPU on low-memory or unsupported
GPUs. Use `cuda` to require CUDA and receive an explicit error if it is
unavailable. CPU processing can take much longer. FFmpeg video/audio decoding
still uses the CPU.

Install the frontend dependencies:

```powershell
cd D:\BlockTxm_MultiMeeting\frontend
npm.cmd ci
cd D:\BlockTxm_MultiMeeting
```

Install FFmpeg and verify both tools are on `PATH`:

```powershell
ffmpeg -version
ffprobe -version
```

## Configure API credentials

On a new machine, create a local `.env` from the template:

```powershell
cd D:\BlockTxm_MultiMeeting
Copy-Item .env.example .env
notepad .env
```

Replace every placeholder with the real Auth0, Brain/Zoho gateway, endpoint,
and Hugging Face values provided by your organization. Use an HTTPS gateway
URL. Do not share or upload `.env` or the legacy local `env` credentials file.
`.env.example` is the shareable template and contains placeholders only.

The current local checkout may already have a legacy `env` file. If it contains
your valid settings, keep using it and do not create a placeholder `.env` over
those settings: the loader reads `.env` first and only fills missing values
from `env`. For a clean machine or WorkDrive copy, create `.env` and enter the
real values there.

For diarization, ensure the Hugging Face account/token has access to the
speaker-diarization model required by the configured WhisperX installation.

## Complete end-to-end startup

The normal runtime flow is:

```text
Zoho/Brain API -> download MP4 -> FFmpeg audio extraction
  -> WhisperX/Pyannote timestamped diarization JSON
  -> webcamONOFF TalkNet/OCR evidence using those timestamps
  -> clean named transcript -> searchable passages -> embeddings
  -> FastAPI top-k semantic/keyword retrieval -> Ollama answer
  -> React/Vite frontend with meeting and timestamp citations
```

### 1. Configure Python

```powershell
cd D:\BlockTxm_MultiMeeting
py -3.11 --version
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

Install Node.js 20.19+ or 22.12+, FFmpeg, and Ollama separately. Tesseract is
only needed for the optional separate identity workflow; the active hybrid
pipeline uses PaddleOCR from its dedicated environment.

### 2. Configure API credentials

```powershell
Copy-Item .env.example .env
notepad .env
```

Enter the organization-issued Auth0 client credentials, Zoho/Brain API
endpoint, Hugging Face token, and related settings. Never commit or upload
`.env` or the legacy `env` file.

### 3. Start Ollama

```powershell
ollama pull qwen2.5:3b
ollama list
```

Ollama must remain running while chat, summary, decision, and action-item
features are used. The backend uses `http://localhost:11434/api/chat`.

### 4. Process Zoho recordings and create embeddings

```powershell
cd D:\BlockTxm_MultiMeeting
.\.venv\Scripts\Activate.ps1
python main.py
```

`main.py` runs the complete active pipeline in
`zoho_hybrid_pipeline/pipeline.py`. It processes one pending meeting by default.
Use `--limit`, `--limit all`, or `--recording-id` to choose recordings:

```powershell
python main.py --limit 3
python main.py --recording-id "REPLACE_WITH_RECORDING_ID"
```

For continuous ingestion, run `python main.py --watch`. It processes all
currently pending recordings immediately, waits two hours after the batch ends,
then checks Zoho again. Keep this process running; press Ctrl+C to stop it.
Failed cycles are logged and retried at the next poll. The worker processes
recordings returned by the configured inventory endpoint; if that endpoint
returns paginated results, pagination must be added before claiming complete
inventory coverage.

For each selected recording:

1. `fetch_meetings.py` obtains an Auth0 token and loads the Zoho inventory.
2. The hybrid pipeline downloads and validates the original MP4.
3. FFmpeg extracts mono 16 kHz WAV audio.
4. `whisperx_full_diarization/run_pipeline.py` creates a timestamped
   transcription and Pyannote diarization JSON.
5. `Zoho_ASD_Test/webcamONOFF/run_pipeline.py` consumes that JSON and matches
   diarization turns with TalkNet, OCR, and webcam-off evidence.
6. The pipeline validates the timestamp/speaker alignment and writes the clean
   named transcript and searchable passages.
7. SentenceTransformer creates normalized vectors for those passages.
8. The FastAPI backend retrieves the top passages using semantic and keyword
   search, then asks Ollama to generate an answer from the cited evidence.
9. Temporary audio and intermediate files are cleaned after successful
   processing; source video and final artifacts remain in the data directory.

Embeddings are generated during ingestion; Ollama is used later for answer
generation, not for transcription, diarization, or embedding.

The processed chat data is stored under:

```text
data\zoho_hybrid_pipeline\recordings\<recording_id>\
    original.mp4
    transcripts\diarization_named.json
    transcripts\searchable_passages.json
    embeddings\embeddings.npy
    embeddings\embedding_metadata.json
    manifest.json
```

The source video is retained for later review. The canonical WhisperX
diarization is kept separately from the clean named transcript so the two
evidence sources can be inspected independently.

## Configure and start Ollama

Ollama must be running locally and the application expects the model
`qwen2.5:3b`. In a terminal:

```powershell
ollama pull qwen2.5:3b
ollama list
```

Keep the Ollama service running while using chat, summaries, decisions, and
action-item extraction. The backend calls its local API at
`http://localhost:11434/api/chat`.

## Run the application

You can process Zoho meetings with the ingestion commands above, or upload an
MP4 from the **Videos** section in the frontend. The backend runs the existing
hybrid diarization, clean transcript, and embedding pipeline for uploads and
reports stage progress. Process at least one meeting before asking questions.
Then use two terminals for the application, plus a third terminal if you want
automatic Zoho ingestion.
The displayed percentage represents completed processing milestones, not a
time-based estimate, so it may remain steady during long diarization stages.

**Terminal 1 — FastAPI backend**

```powershell
cd D:\BlockTxm_MultiMeeting
.\.venv\Scripts\Activate.ps1
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Wait for `Application startup complete.` The backend discovers chat-ready
recordings from both `data/recordings/` and
`data/zoho_hybrid_pipeline/recordings/`.

The backend call sequence is:

1. `app.py` creates the FastAPI application.
2. `app.py` discovers processed recordings from both supported data roots.
3. It loads a selected meeting for focused chat, or searches each ready
   meeting's vectors and keyword index for global chat.
4. `/api/chat` sends the top retrieved transcript evidence to the local Ollama
   chat API and validates citations against those turns.
5. Global citations include meeting title, timestamp, and speaker label so
   users can identify and open the relevant meeting.
6. Verified participant names are used when supported; otherwise responses use
   the hybrid transcript's speaker label or a neutral label such as `Speaker 2`.

**Terminal 2 — React frontend**

```powershell
cd D:\BlockTxm_MultiMeeting\frontend
npm.cmd run dev -- --host 127.0.0.1
```

Open the local URL printed by Vite, normally
`http://127.0.0.1:5173`. Use **All meetings** to search globally, upload an MP4
from **Videos**, or select a ready video for meeting-specific chat. Global
answers show matching meetings and transcript moments; choose **Open this
meeting** to switch to focused follow-up without discarding the global answer.
Conversation threads and per-browser meeting-title overrides are saved in that
browser's local storage. Deleting a conversation removes only that local chat;
it does not delete or rewrite a meeting, transcript, or embedding. Local browser
storage is separated by browser profile, not by authenticated application user;
shared multi-user accounts require authentication and a server-side store.

**Terminal 3 — continuous Zoho ingestion (optional)**

```powershell
cd D:\BlockTxm_MultiMeeting
.\.venv\Scripts\Activate.ps1
python main.py --watch
```

The first poll starts immediately. The worker drains the available backlog
before sleeping; each later inventory check begins two hours after the previous
processing cycle finishes. Chat can use a recording once its transcript and
embedding files are complete. The frontend refreshes the meeting list
periodically, so ready recordings appear without restarting the app. Run only
one worker instance. Keep the worker and backend on the same machine and data
directory unless you configure shared persistent storage.

The frontend call sequence is:

1. `frontend/src/main.jsx` mounts the React application.
2. `frontend/src/App.jsx` calls `GET /api/meetings`.
3. Selecting a meeting calls `POST /api/select-recording`.
4. A chat or extraction request calls `POST /api/chat`.
5. The backend response is rendered by the React structured-result components.
6. Global results link to the meeting and timestamp; speaker IDs remain
   internal while the UI presents supported names or readable speaker labels.

## Verify the backend

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health | Format-List
Invoke-RestMethod http://127.0.0.1:8000/api/meetings |
    ConvertTo-Json -Depth 5
```

Run one chat request:

```powershell
$body = @{
    question = "What was discussed about the project? Cite the supporting turns."
    recording_id = "PASTE_A_CHAT_READY_RECORDING_ID_HERE"
} | ConvertTo-Json -Depth 10

$response = Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/api/chat" `
    -Method POST `
    -ContentType "application/json" `
    -Body $body `
    -TimeoutSec 900

$response.answer
$response.evidence | Format-Table turn_id, timestamp, participant_name, identity_status, text -Wrap
```

## Run automated checks

From the project root with `.venv` active:

```powershell
python -m py_compile app.py
python -m unittest discover -s tests -v
```

Build the frontend:

```powershell
cd D:\BlockTxm_MultiMeeting\frontend
npm.cmd run build
```

Unit tests mock Ollama; they do not require live model responses. A live answer
with HTTP 200 can still be inaccurate, so check the returned supporting turns
against the transcript.

## File-purpose reference

| File or folder | Purpose |
|---|---|
| `main.py` | CLI entry point to the complete Zoho-to-chat ingestion pipeline. |
| `fetch_meetings.py` | Auth0 authentication and Zoho/Brain API recording inventory operations. |
| `zoho_hybrid_pipeline/pipeline.py` | Main Zoho download, audio, diarization, webcamONOFF, transcript, embedding, manifest, and log orchestration. |
| `zoho_hybrid_pipeline/urllib_downloader.py` | Resumable authenticated recording download transport. |
| `auto_main.py` | Shared searchable-passage embedding helper and retained legacy utilities. |
| `local_recording.py` | MP4 upload validation, processing job tracking, and selected-Zoho pipeline routing. |
| `whisperx_full_diarization/run_pipeline.py` | WhisperX alignment/transcription and Pyannote speaker diarization. |
| `Zoho_ASD_Test/webcamONOFF/` | Active hybrid runner: timed audio diarization input, TalkNet/OCR, webcam-off fallback, and evidence merge. |
| `Zoho_ASD_Test/TalkNetUse/` | Active adapters called by the hybrid runner; omit unused experiments when preparing a source-only release. |
| `Zoho_ASD_Test/model/fast-asd/talknet/` | TalkNet/S3FD inference source and license; model checkpoint files are downloaded separately. |
| `Zoho_ASD_Test/webcamoff/` | Active webcam-off participant-state/OCR fallback. |
| `requirements-hybrid.txt` | Dependencies for the TalkNet/PaddleOCR environment. |
| `speaker_identification/pipeline.py` | Optional MP4 identity post-processing and evidence aggregation. |
| `speaker_identification/video_sync.py` | FFprobe/PyAV timing, stream-offset calculation, and lazy frame decoding. |
| `speaker_identification/participant_detector.py` | YuNet face/localization model. It does not recognize identities. |
| `speaker_identification/participant_tracker.py` | Short-gap spatial tracking of face boxes. |
| `speaker_identification/mouth_motion_analyzer.py` | Candidate-only mouth-region optical-flow evidence. |
| `speaker_identification/participant_ocr.py` | Tesseract full-frame OCR and Zoom name-strip OCR. |
| `speaker_identification/layout_classifier.py` | Participant sidebar, tile, browser chrome, and shared-screen layout classification. |
| `speaker_identification/participant_ui_detector.py` | Meeting active-border/tile detection and participant-name evidence. |
| `speaker_identification/speaker_ui_matcher.py` | Matches UI evidence to Pyannote turns and reconciles OCR name variants. |
| `speaker_identification/identity_resolver.py` | Applies trusted mappings and fail-closed verified/unverified/unknown rules. |
| `speaker_identification/schemas.py` | Creates additive identified transcripts and clean speaker-turn JSON. |
| `speaker_identification/manual_identity_store.py` | Validates human-reviewed speaker name mappings. |
| `speaker_identification/device_manager.py` | CUDA/CPU component device reporting and fallback policy. |
| `app.py` | FastAPI routes, recording discovery, retrieval, Ollama generation, citations, and identity display gating. |
| `speaker_identification/` | Identity-review code imported by the backend; separate from the primary hybrid name-evidence stage. |
| `project_config.py` | Environment configuration, data paths, and FFmpeg discovery. |
| `tests/`, `zoho_hybrid_pipeline/tests/` | Backend, API, and pipeline regression coverage. |
| `frontend/src/main.jsx` | React application entry point. |
| `frontend/src/App.jsx` | Meeting selection, chat, summaries, decisions, action items, and evidence UI. |
| `frontend/src/App.css` | Meeting, chat, source-card, and responsive interface styles. |
| `frontend/src/speakerLabel.test.js` | Tests real-name display only for verified identities. |
| `PROJECT_GUIDE.md` | End-to-end architecture and generated-artifact reference. |
| `requirements.txt` | Backend and WhisperX/Pyannote dependencies. |
| `frontend/package.json` / `frontend/package-lock.json` | Frontend commands and reproducible npm dependency versions. |
| `README.md` | Installation and complete start/run reference. |

## Data, credentials, and sharing

- `data/`, model caches, and downloaded weights are generated/local and should
  not be uploaded with source.
- `.env` and `env` may contain secrets; keep them local and never share them.
- `.env.example` is a placeholder template and can be shared.
- `frontend/node_modules/`, `frontend/dist/`, `.venv/`, caches, and Python
  `__pycache__/` folders are regenerated from the setup steps above.
- The project `.gitignore` excludes these local/generated files. Check the
  WorkDrive upload selection separately; WorkDrive may not apply `.gitignore`.

See [PROJECT_GUIDE.md](./PROJECT_GUIDE.md) for the architecture and file/folder
responsibilities.
