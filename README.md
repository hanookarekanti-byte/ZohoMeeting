# ZohoMeetingIQ Multi-Meeting Assistant

ZohoMeetingIQ fetches meeting recordings from the configured Zoho/Brain API,
transcribes and diarizes their audio, builds searchable transcript passages
and sentence embeddings, then provides a local chat interface for querying
the processed meetings.

The application has three parts:

1. **Ingestion** — API inventory, recording download, audio extraction,
   WhisperX transcription and diarization, passage creation, and embeddings.
2. **Backend** — FastAPI meeting selection, hybrid transcript retrieval,
   evidence-grounded answers, summaries, decisions, and action items.
3. **Frontend** — React/Vite user interface for selecting meetings and
   chatting with their transcripts.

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
- Tesseract 5 with English trained data for participant-label OCR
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

Ingestion selects CUDA for transcription, diarization, and embeddings when
PyTorch reports a usable CUDA device. If a CUDA runtime error occurs, those
stages retry on CPU. FFmpeg video/audio decoding still uses the CPU.

Install the frontend dependencies:

```powershell
cd D:\BlockTxm_MultiMeeting\frontend
npm ci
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
Zoho/Brain API
  -> fetch_meetings.py
  -> scripts/download_zoho_recording.py
  -> FFmpeg audio extraction
  -> WhisperX transcription/alignment
  -> Pyannote diarization
  -> searchable passages
  -> SentenceTransformer embeddings
  -> FastAPI backend
  -> React/Vite frontend
  -> Ollama Qwen 2.5:3B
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

Install Node.js 20.19+ or 22.12+, FFmpeg, Tesseract 5, and Ollama separately.
The project does not install Tesseract or Ollama from `requirements.txt`.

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

`main.py` calls `process_pending_recordings()` in `auto_main.py`.
`PROCESS_LIMIT` is a positive integer or `"all"`:

```python
PROCESS_LIMIT: int | str = 8
```

For each selected recording:

1. `fetch_meetings.py` obtains an Auth0 token and loads the API inventory.
2. `scripts/download_zoho_recording.py` downloads the original MP4.
3. FFmpeg extracts mono 16 kHz WAV audio.
4. `whisperx_full_diarization/run_pipeline.py` runs WhisperX/base and Pyannote.
5. `auto_main.py` writes `transcripts/diarized_transcript.json`.
6. `auto_main.py` groups transcript turns into
   `transcripts/searchable_passages.json`.
7. `SentenceTransformer(all-MiniLM-L6-v2)` converts each passage into a
   normalized 384-dimensional vector.
8. `auto_main.py` writes `embeddings/embeddings.npy` and
   `embeddings/embedding_metadata.json`.
9. The optional identity stage may add speaker sidecars without changing the
   canonical transcript.
10. Temporary audio/intermediate files are cleaned after successful processing.

The embedding stage is not Ollama. Ollama is started only for answer generation
after retrieval.

The processed chat data is stored under:

```text
data\recordings\<recording_id>\
    transcripts\diarized_transcript.json
    transcripts\searchable_passages.json
    embeddings\embeddings.npy
    embeddings\embedding_metadata.json
    speaker_identification\speaker_map.json
    speaker_identification\identity_evidence.json
    speaker_identification\identified_transcript.json
```

Speaker identification is an optional local stage. It uses YuNet only to locate
faces, short-gap spatial tracking, optical flow around the mouth region, and
Tesseract OCR for displayed tile labels. It does not use face recognition.
OCR and optical-flow matches alone remain `UNVERIFIED`; only a first-party
speaker mapping or human confirmation can be `VERIFIED` until a validated
ground-truth evaluation exists. Missing video, models, OCR, synchronization, or
active-speaker evidence results in `UNKNOWN` rather than a guessed name.

The canonical `transcripts\diarized_transcript.json` is never overwritten.
Identity outputs are sidecars under `speaker_identification\`. The source MP4
is retained after successful ingestion; temporary WAV/chunk files are removed.

Install the optional Python dependencies through `requirements.txt`. Install
Tesseract 5 separately and include English trained data. The Python wrapper
does not install the OCR engine. Set the executable path if it is not on
`PATH`:

```powershell
$env:ZOHOMEETINGIQ_TESSERACT_CMD = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

Download and verify the small MIT-licensed YuNet detector model:

```powershell
python -m speaker_identification.download_yunet
```

The command downloads a 232,589-byte model from OpenCV Zoo and verifies its
SHA-256 before storing it in
`$HOME\.cache\zohomeetingiq\speaker_identity\`. To process an existing recording
locally without making Zoho API calls:

```powershell
python -m speaker_identification --recording-id '<recording_id>'
```

This command requires both `original.mp4` and
`transcripts\diarized_transcript.json` in that recording's folder. Current
local videos do not have matching non-empty diarized transcripts, so do not
expect them to yield speaker names.

See the [speaker identity setup guide](docs/SPEAKER_IDENTITY_SETUP.md),
[hardware/GPU report](docs/HARDWARE_AND_GPU_REPORT.md), and
[identity validation report](tests/speaker_identity_validation_report.md) for
setup, measured environment, and current validation limitations.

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

Process at least one meeting before starting chat. Then use two terminals.

**Terminal 1 — FastAPI backend**

```powershell
cd D:\BlockTxm_MultiMeeting
.\.venv\Scripts\Activate.ps1
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Wait for `Application startup complete.` The backend attempts to load a
chat-ready recording at startup.

The backend call sequence is:

1. `app.py` creates the FastAPI application.
2. `app.py` discovers processed recordings under `data/recordings`.
3. It loads the selected transcript, passages, embeddings, and identity map.
4. `/api/chat` creates a hybrid retrieval context from semantic embeddings,
   BM25 keyword matching, and chronological transcript turns.
5. `app.py` validates turn citations and calls the local Ollama chat API.
6. Only `VERIFIED` identity mappings are replaced with participant names.
7. `UNVERIFIED` and `UNKNOWN` speakers remain `SPEAKER_XX`.

**Terminal 2 — React frontend**

```powershell
cd D:\BlockTxm_MultiMeeting\frontend
npm run dev -- --host 127.0.0.1
```

Open the local URL printed by Vite, normally 
`http://127.0.0.1:5173`. Select a meeting marked **Ready to chat** and ask a
question.

The frontend call sequence is:

1. `frontend/src/main.jsx` mounts the React application.
2. `frontend/src/App.jsx` calls `GET /api/meetings`.
3. Selecting a meeting calls `POST /api/select-recording`.
4. A chat or extraction request calls `POST /api/chat`.
5. The backend response is rendered by the React structured-result components.
6. Source cards display verified names only; unresolved speakers display their
   diarization IDs.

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
npm run build
```

Unit tests mock Ollama; they do not require live model responses. A live answer
with HTTP 200 can still be inaccurate, so check the returned supporting turns
against the transcript.

## File-purpose reference

| File or folder | Purpose |
|---|---|
| `main.py` | One-shot ingestion entry point. Controls API recordings processed with `PROCESS_LIMIT`. |
| `fetch_meetings.py` | Auth0 authentication and Zoho/Brain API recording inventory operations. |
| `scripts/download_zoho_recording.py` | Authenticated MP4 download and local recording setup. |
| `auto_main.py` | Main orchestration for download, FFmpeg, transcription, diarization, passages, embeddings, identity sidecars, and cleanup. |
| `whisperx_full_diarization/run_pipeline.py` | WhisperX alignment/transcription and Pyannote speaker diarization. |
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
| `similarity_search.py` | Standalone local embedding retrieval/QA utility. |
| `frontend/src/main.jsx` | React application entry point. |
| `frontend/src/App.jsx` | Meeting selection, chat, summaries, decisions, action items, and evidence UI. |
| `frontend/src/App.css` | Meeting, chat, source-card, and responsive interface styles. |
| `frontend/src/speakerLabel.test.js` | Tests real-name display only for verified identities. |
| `videoExtraction/videoextraction.py` | Standalone local MP4 speaker-timeline and visual-evidence extractor. |
| `speaker_identity_design.md` | Detailed identity architecture, policies, limitations, and implemented results. |
| `PROJECT_GUIDE.md` | End-to-end architecture and generated-artifact reference. |
| `requirements.txt` | Pinned Python runtime and model-processing dependencies. |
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
