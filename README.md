# ZohoMeetingIQ Multi-Meeting Assistant

ZohoMeetingIQ processes Zoho recordings and local MP4 uploads into diarized,
speaker-labeled transcripts and searchable embeddings. Its global chat searches
transcript-ready meetings, cites the meeting and timestamp behind each answer,
and lets you open a match for meeting-specific follow-up questions.

The application has three parts:

1. **Ingestion** — Zoho inventory and R2-backed MP4s or manual MP4 uploads,
   WhisperX transcription/diarization, the webcam-on/off hybrid stage, clean
   transcript creation, and embeddings.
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
Zoho/Brain API inventory
  |-- generated transcript -> provisional passages + embeddings in PostgreSQL
  |                            -> single-meeting chat is available
  \-- skip complete records; fetch source MP4 from R2 or Zoho
  -> temporary processing workspace -> FFmpeg audio extraction
  -> WhisperX transcription, alignment, and Pyannote diarization
  -> timestamped diarization JSON
  -> webcamONOFF visual/OCR evidence, using those diarization timestamps
  -> clean named transcript and final searchable passages replace provisional data
  -> SentenceTransformer embeddings
  -> FastAPI retrieval (top passages + keyword/semantic ranking)
  -> Ollama answer generation with transcript citations
  -> React/Vite frontend
```

If a visual identity helper crashes with a Windows access violation, the
pipeline records the affected stage as degraded and continues from the available
WhisperX/TalkNet evidence so transcript indexing can finish. Speaker names may
remain unresolved for that recording.

If the WhisperX/Pyannote worker exits with a Windows access violation after
transcribing its chunks, the worker resumes from those saved chunks without
speaker diarization. The transcript can still be indexed and searched, but
speaker attribution and identity processing are skipped for that recording.

The full pipeline is implemented by
`backend/zoho_hybrid_pipeline/pipeline.py` and is started with `python main.py`
from the repository root. The root entry point delegates to the backend for
compatibility. Zoho and manual MP4 sources are stored in
Cloudflare R2. The existing processing stages still use a temporary local
workspace because FFmpeg and the diarization models require a seekable file;
the source video is not retained there after successful processing. The
webcam-on/off code is required runtime source even though its current folder is
named `Zoho_ASD_Test`; only the specific active runner, its dependencies,
model source, and required tests belong in a clean source release. Unrelated
experiments, sample recordings, outputs, local environments, and weights do
not.

Speaker diarization IDs and TalkNet face-track IDs are different identifiers;
the hybrid stage matches them using timestamped evidence. Automatically
detected names remain evidence-based suggestions, not guaranteed verified
identities. Uncertain or conflicting results should remain `Unknown`.

## Repository and folder guide

| Path | Purpose and status |
|---|---|
| `main.py` | Root compatibility launcher for the backend ingestion worker. |
| `backend/` | FastAPI app, ingestion worker, Python modules, backend dependencies, scripts, tests, and backend deployment units. |
| `backend/zoho_hybrid_pipeline/` | Zoho download, WhisperX diarization, webcam-on/off orchestration, transcript validation, passages, and indexing. |
| `backend/auto_main.py` | Shared searchable-passage embedding helper and legacy ingestion utilities. |
| `backend/fetch_meetings.py` | Zoho/Brain API authentication and recording inventory. |
| `backend/whisperx_full_diarization/` | Active chunked audio transcription, alignment, and speaker diarization implementation. |
| `backend/Zoho_ASD_Test/webcamONOFF/` | Active hybrid identity runner that consumes the WhisperX timestamped diarization file. |
| `backend/Zoho_ASD_Test/TalkNetUse/` and `backend/Zoho_ASD_Test/model/fast-asd/talknet/` | Runtime code used by the active hybrid runner; model weights are downloaded separately. |
| `backend/Zoho_ASD_Test/webcamoff/` | Active OCR/microphone-state fallback for unresolved diarization turns. |
| `backend/speaker_identification/` | Separate optional post-processing path; not required by the primary Zoho-to-chat workflow. |
| `frontend/` | React/Vite user interface. |
| `backend/transcriptImplementation/` | Zoho provisional-transcript ingestion service and its isolated SQLite prototype. |
| `backend/scripts/` | Supporting backend utilities. |
| `backend/tests/` and `backend/zoho_hybrid_pipeline/tests/` | Backend, ingestion, and active pipeline regression tests. |
| `docs/` | Setup, hardware, and speaker-identity documentation. |
| `data/` | Local recordings, transcripts, indexes, caches, and generated processing state; not source code. |
| `backups/`, `deliverables/`, `experiments/`, `videoExtraction/` | Archives or separate experiments; exclude from the clean application source release. |
| `.venv/`, `backend/Zoho_ASD_Test/.venv-talknet/` | Local Python environments; recreate them rather than sharing them. |

Important backend files include `backend/app.py` (FastAPI API and retrieval),
`backend/project_config.py` (local paths and runtime configuration),
`backend/requirements.txt` (Python dependencies), and
`backend/.env.example` (credential placeholders). The root `main.py` remains
the compatibility entry point for the backend worker.

Backend secrets belong in `backend/.env`, created from
`backend/.env.example`. The frontend receives only its public API origin via
`frontend/.env` (`VITE_API_BASE_URL`) or the frontend host's build environment.
Never put database, Zoho, R2, login, or other private credentials in a `VITE_`
variable.

## Model and external-tool guide

Models and weights are downloaded or supplied locally; they are not source
files and must not be committed with the project. The exact model configuration
used by each workflow is:

| Model/tool | Purpose | Workflow and setup notes |
|---|---|---|
| WhisperX ASR, default `base` | Converts meeting audio to words and timestamps. | Active pipeline; `backend/whisperx_full_diarization/run_pipeline.py` accepts `--model` and `--language`. |
| WhisperX alignment model | Refines word-level timestamps for the detected/configured language. | Loaded by WhisperX; model choice depends on language and is cached locally. |
| Pyannote diarization pipeline | Groups speech into anonymous audio speaker IDs. | Loaded through WhisperX's `DiarizationPipeline`; requires a private Hugging Face token and access to the checkpoint selected by the installed WhisperX/Pyannote stack. The checkpoint name is not explicitly pinned in the root pipeline code. |
| `sentence-transformers/all-MiniLM-L6-v2` | Creates normalized 384-dimensional passage vectors for semantic retrieval. | Active ingestion; cached/downloaded by SentenceTransformers. |
| Ollama `qwen2.5:3b` | Generates chat answers, summaries, decisions, and action items from retrieved transcript context. | Active local backend; install and run Ollama separately. |
| OpenCV Zoo YuNet | Locates faces; it does not recognize a person's identity. | Optional `backend/speaker_identification/` stage; model is downloaded and checksum-verified by `python -m backend.speaker_identification.download_yunet`. |
| TalkNet `pretrain_TalkSet.model` | Scores whether detected face tracks are active speakers. | Active webcam-on/off stage; the checkpoint is separate from source and TalkNet can use CPU when CUDA is unavailable or fails. |
| S3FD `sfd_face.pth` | Detects face boxes for TalkNet. | Active webcam-on/off stage; separate local checkpoint, not a participant-recognition model. |
| PaddleOCR | Reads names displayed in participant video tiles. | Active hybrid stage. OCR output is evidence, not proof of identity. |
| Tesseract 5 | Reads participant labels in the optional separate identity workflow. | Not required for the primary Zoho-to-chat hybrid pipeline. |
| FFmpeg / FFprobe | Extracts audio and reads/processes media streams. | External system tools, not machine-learning models; they must be on `PATH`. |

TalkNet uses the dedicated `.venv-talknet` environment by default; its
interpreter is configurable with `ZOHOMEETINGIQ_TALKNET_PYTHON`. PaddleOCR
participant-name extraction and webcam-off evidence use
`backend/Zoho_ASD_Test/webcamoff/.venv` when available, so they can use its CUDA-enabled
PaddlePaddle build instead of the CPU-only package in `.venv-talknet`.
`ZOHOMEETINGIQ_WEBCAMOFF_PYTHON` overrides that interpreter. If the dedicated
OCR environment is absent, the hybrid interpreter remains the fallback.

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
- The application uses PostgreSQL for meeting status, searchable transcript
  passages, and embeddings; Cloudflare R2 holds source MP4s while processing
  and generated transcript/embedding artifact files afterward. Completed and
  terminally skipped source MP4s are deleted from R2. A failed Zoho attempt
  deletes its source and downloads it again on retry. Manual-upload sources
  stay in R2 during durable retries and are deleted after success or the final
  failed attempt. Worker disk is temporary processing space. R2 deletion
  failures are reported and retried from PostgreSQL during a later worker
  inventory cycle.
- Model weights are cached separately from worker scratch. Set
  `ZOHOMEETINGIQ_MODEL_CACHE_DIR` and `PADDLE_PDX_CACHE_HOME` to persistent
  cache storage on production hosts; media/audio/frame work belongs on the
  ephemeral scratch mount.
- Existing local Zoho archives and Cloudinary uploads are not migrated
  automatically. A Zoho full refresh reprocesses the current inventory and
  downloads fresh source videos from Zoho and replaces their matching R2
  objects; legacy manual uploads must be re-uploaded or migrated separately.
- Ollama, the backend, and the frontend are configured for local development.
  The current setup is a prototype, not a secured multi-user or public-hosting
  deployment.
- The ingestion flow removes temporary audio and intermediate files after
  each processing attempt, including failures. The R2 source MP4 is removed
  after each completed or failed processing attempt; generated artifacts remain
  in R2. A manual upload's staging file is deleted immediately after R2
  verifies the upload; processing uses one seekable temporary worker copy
  because the media tools require a local file.
  The temporary verbose run log is removed when the worker process exits.
- Console output redacts absolute worker paths. Recording readiness, cloud
  object locations, and error summaries are written to PostgreSQL
  `application_logs`; processed meetings are chat-ready only after their
  searchable transcript and embeddings are persisted.

## Requirements

- Windows 10/11, 64-bit
- Python 3.11 (recommended; the project dependencies were validated with 3.11)
- Node.js 20.19+ or 22.12+ and npm
- FFmpeg including `ffmpeg.exe` and `ffprobe.exe`, available on `PATH` or
  discoverable through `project_config`
- Tesseract 5 only if using the optional `backend/speaker_identification/` workflow
- Ollama installed and running locally
- Zoho/Brain API credentials; production app-login secrets are configured separately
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
python -m pip install -r backend\requirements.txt
```

### Local PostgreSQL setup

The project uses PostgreSQL for users, meetings, participants, searchable
transcript segments, and embeddings. Cloudflare R2 stores original Zoho and
manual-upload MP4s plus generated transcript and embedding artifacts. R2's
S3-compatible multipart upload keeps a large upload—such as a 280 MB MP4—as
one logical object; parts are not separate playable video files and do not
need FFmpeg concatenation. During processing, the worker downloads a
temporary seekable copy, then removes its working files after successful
persistence. The R2 bucket should remain private. Meeting video playback is
disabled by default; transcript chat and evidence remain available after the
source video is deleted.

Copy the credential template and set `DATABASE_URL`:

```powershell
Copy-Item backend\.env.example backend\.env
```

Set `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, and
`R2_BUCKET_NAME` in `backend\.env`. Use an R2 S3 API token with access limited to the
video bucket. `R2_ENDPOINT` may be left blank to derive the account endpoint;
`R2_VIDEO_PREFIX` selects the object-key prefix.

Initialize the dedicated schema:

```powershell
python backend\scripts\setup_postgresql.py
```

When processed local meeting artifacts contain
`embeddings/embedding_metadata.json` and `embeddings/embeddings.npy`, sync them
with:

```powershell
python backend\scripts\setup_postgresql.py --sync-data
```

The current sync stores embeddings as `float32` binary values in PostgreSQL.
Database-native similarity search requires installing `pgvector`; keep using
FAISS until that extension is available.

### Frontend/backend deployment boundary

The deployment target has not been selected. The Vercel and GCP/systemd
instructions below are reference examples, not a validated production
deployment.

Use a static frontend host (Vercel is one option) for the React frontend. Do
not run the existing FastAPI, WhisperX, TalkNet, PaddleOCR, FFmpeg, or embedding
worker inside a Vercel serverless function. Run the FastAPI service separately,
and run the long-running media pipeline on a GPU-capable worker with access to
hosted PostgreSQL and the private R2 bucket. Configure the frontend to call the
deployed API directly; do not proxy large video uploads through a Vercel
function. The current upload endpoint stages the file on the API host, uploads
it to R2, then processes it from R2. Keep R2 credentials on the API/worker.
Direct browser-to-R2 multipart uploads can be added later with narrowly
scoped, short-lived upload authorization if API ingress becomes a bottleneck.

### Production worker: single-GPU deployment

The deployment examples below describe one supervised GPU worker, one deployed
FastAPI service, the Vercel frontend, hosted PostgreSQL, and a private R2
bucket. Keep the existing processing order. The worker uses cloud storage and
PostgreSQL for durable meeting data, but needs temporary seekable files on its
worker scratch disk while FFmpeg and the diarization models run. Point both
pipeline and hybrid output at a dedicated scratch mount; do not use a Vercel
function's filesystem or the developer's workstation as production storage.

`main.py --watch` checks Zoho immediately, then checks every three hours while
the supervised process remains alive. PostgreSQL's session-level advisory lock
allows only one ingestion process at a time; a second invocation exits without
starting another pipeline. For this lock, provide a direct or session-pooled
PostgreSQL connection in `INGESTION_LOCK_DATABASE_URL`. Do not use a
transaction-pooling URL for the lock connection. `DATABASE_URL` and
`INGESTION_LOCK_DATABASE_URL` must point to the same PostgreSQL database. The
lock is released when the worker exits or loses its database connection. A
host/process supervisor must restart it after failures.

The repository includes a systemd unit template for a Linux GPU VM at
[`backend/deploy/gcp/meetingiq-worker.service`](./backend/deploy/gcp/meetingiq-worker.service).
It expects the application under `/opt/meetingiq`, a scratch mount at
`/mnt/meetingiq-scratch`, and a protected environment file at
`/etc/meetingiq/worker.env`. Create that environment file with the production
Zoho/Auth0 integration, Hugging Face, R2, PostgreSQL, and model settings; do
not commit it. The API service also needs the app-login secrets described below.
At minimum, configure:

```text
DATABASE_URL=<hosted PostgreSQL URL for application queries>
INGESTION_LOCK_DATABASE_URL=<direct or session PostgreSQL URL for worker lock>
BRAIN_LOCAL_DATA_DIR=/mnt/meetingiq-scratch/data
ZOHOMEETINGIQ_HYBRID_OUTPUT_ROOT=/mnt/meetingiq-scratch/hybrid-output
ZOHOMEETINGIQ_MODEL_CACHE_DIR=/mnt/meetingiq-model-cache/huggingface-torch
PADDLE_PDX_CACHE_HOME=/mnt/meetingiq-model-cache/paddlex
```

Mount and permission both disks before enabling the unit. The scratch disk
holds only disposable media/runtime files; the separate model-cache disk must
persist across VM restarts to avoid downloading model weights again. Install
the unit and start the supervised worker with:

```bash
sudo install -D -m 0644 backend/deploy/gcp/meetingiq-worker.service \
  /etc/systemd/system/meetingiq-worker.service
sudo systemctl daemon-reload
sudo systemctl enable --now meetingiq-worker
sudo systemctl status meetingiq-worker
sudo journalctl -u meetingiq-worker -f
```

The API has a separate systemd unit and environment file. It binds only to
loopback on port 8001; put it behind an HTTPS reverse proxy or a private
load-balancer listener. Keep Ollama on the same host for the default
`http://127.0.0.1:11434` endpoint, or set `OLLAMA_BASE_URL` to a trusted HTTPS
endpoint. Do not expose Ollama directly to the public internet.

Configure `/etc/meetingiq/api.env` with the database URL, production login
secrets, the exact HTTPS Vercel origin in `FRONTEND_ORIGINS`, R2 credentials,
and paths to the persistent model cache and scratch disk. Install and start
the API service:

```bash
sudo install -D -m 0644 backend/deploy/gcp/meetingiq-api.service \
  /etc/systemd/system/meetingiq-api.service
sudo systemctl daemon-reload
sudo systemctl enable --now meetingiq-api
sudo systemctl status meetingiq-api
sudo journalctl -u meetingiq-api -f
```

Configure the HTTPS reverse proxy to forward requests to `127.0.0.1:8001`,
including large upload bodies and long-running chat requests. Monitor
`/api/health`; it returns HTTP 503 when PostgreSQL is unreachable. The
production API rejects startup if login secrets, HTTPS frontend origins, or an
unsafe remote Ollama URL are configured incorrectly.

### Deploy the frontend to Vercel

The React/Vite frontend can be deployed independently. In the Vercel project,
set the **Root Directory** to `frontend`, select the Vite preset, build with
`npm run build`, and use `dist` as the output directory. The frontend signs in
through the MeetingIQ API; it does not need an Auth0 application or any
authentication secret in Vercel.

Set this Vercel build-time environment variable:

```text
VITE_API_BASE_URL=https://your-api.example.com
```

On the API service, configure these server-side environment variables:

```text
APP_ENV=production
MEETINGIQ_AUTH_DISABLED=false
MEETINGIQ_LOGIN_USERNAME=<one private account name>
MEETINGIQ_LOGIN_PASSWORD_HASH=<Argon2id hash generated by the helper below>
MEETINGIQ_AUTH_SIGNING_KEY=<random secret of at least 32 bytes>
FRONTEND_ORIGINS=https://your-vercel-project.vercel.app
```

Generate the password hash interactively from the repository root with
`python backend/scripts/generate_login_hash.py` (or the matching Python executable in
your virtual environment). The password is read without echo and is not saved;
store only the printed hash in the API's secret manager. Generate a separate
signing key with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
Do not put the password, hash, signing key, database credentials, Zoho
credentials, or R2 credentials in Vercel variables or any `VITE_` variable.
Expose the API and login endpoint only over HTTPS. The browser keeps its
short-lived bearer token in memory only, so refreshing the page requires
signing in again.

The application has one configured login account because meeting and
conversation data is currently a shared workspace, not tenant-isolated. Do not
add multiple accounts until data ownership and authorization are designed.
Every API route except `/api/health`, `/api/auth/login`, and CORS preflight
requires a valid signed access token. The API rejects production startup if
the username, Argon2id hash, or signing key is missing or invalid. Failed
login attempts are temporarily throttled per API process; configure an
ingress/WAF rate limit for `/api/auth/login` before public exposure, especially
if running multiple API replicas.

The unprefixed `AUTH0_DOMAIN`, `AUTH0_AUDIENCE`, `AUTH0_CLIENT_ID`, and
`AUTH0_CLIENT_SECRET` settings remain separate: the Zoho/Brain integration uses
them to access its upstream API. They are not MeetingIQ browser-login
settings. The durable processing-job table is created during PostgreSQL schema
initialization. Job payloads contain R2 object references, not video bytes or
worker-local paths, and status is visible only to the configured account.
Meeting data remains a shared single-user workspace.

Manual uploads are now persisted in PostgreSQL and claimed by the GPU worker
started with `main.py --watch`. The worker checks for queued jobs before each
Zoho inventory cycle, between Zoho recordings, and while waiting for the next
three-hour inventory check. It uses a renewable five-minute lease, retries
failed attempts up to three total attempts, and reclaims jobs after a worker
restart. The authenticated frontend can resume the owner's oldest queued job
after a page refresh. A manual source MP4 remains in R2 during retries and is
deleted when processing succeeds or the job reaches its retry limit. Only one
GPU worker should run: the PostgreSQL advisory lock prevents another watcher
from starting a second pipeline.

For local development, set `APP_ENV=development` and explicitly set
`MEETINGIQ_AUTH_DISABLED=true` in the local `.env`; do not use that bypass
outside localhost development. Vite development mode enables a visible local
bypass that matches the API's loopback-only bypass; production builds never
enable it. The API refuses production startup if the app-login secrets are
missing or the bypass is enabled. Never put database, Zoho, or R2 secrets in
Vercel environment variables; `VITE_` variables are included in browser code.
The production frontend signs in with the API and obtains short-lived R2 video
URLs through protected API routes.

The API still needs a reachable chat model service. The current Ollama
endpoint defaults to `http://127.0.0.1:11434`; configure `OLLAMA_BASE_URL`,
`OLLAMA_MODEL`, and `OLLAMA_TIMEOUT_SECONDS` as needed. Plain HTTP is permitted
only for loopback in production; remote Ollama endpoints must use HTTPS.
Generation uses the configured Ollama GPU first and retries once on CPU when
Ollama reports a CUDA/GPU out-of-memory allocation failure.
Global search considers every chat-ready meeting in the active index and
returns the matching transcript evidence for each response.
Before onboarding production data, verify app login and token validation,
R2 upload/readback/deletion, hosted database recovery, GPU memory, backups,
alerts, and restore procedures. Deploy the FastAPI service separately from
the GPU worker and provide a compatible NVIDIA driver, CUDA-enabled PyTorch,
FFmpeg, the hybrid environment, and downloaded model weights on that worker.

Meeting video playback is not available in the chat frontend. Transcript
timestamps remain as text references, but source videos are not retained for
playback after processing.

Create the hybrid-stage environment as well. This runner uses Torch, TalkNet,
and PaddleOCR, and is intentionally isolated from the backend environment:

```powershell
py -3.11 -m venv .\backend\Zoho_ASD_Test\.venv-talknet
$hybridPython = ".\backend\Zoho_ASD_Test\.venv-talknet\Scripts\python.exe"
& $hybridPython -m pip install --upgrade pip setuptools wheel

# Example NVIDIA Windows install; use the build that matches the actual OS,
# NVIDIA driver, and CUDA support on the target machine.
& $hybridPython -m pip install --force-reinstall torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple

# The CPU PaddlePaddle package provides OCR fallback on any machine.
& $hybridPython -m pip install paddlepaddle==3.2.0
& $hybridPython -m pip install -r backend\requirements-hybrid.txt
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
Linux server. TalkNet participant OCR and webcam-off evidence use
`backend/Zoho_ASD_Test/webcamoff/.venv` when available; follow that folder's
[Windows GPU setup](./backend/Zoho_ASD_Test/webcamoff/README.md#nvidia-gpu-environment-windows)
to install a matching CUDA-enabled PaddlePaddle build. The CPU PaddlePaddle
package in `.venv-talknet` remains the fallback when the dedicated OCR
environment is absent.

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
still uses the CPU. The ingestion entry point limits BLAS thread pools before
loading numerical libraries to reduce their memory overhead. CPU mode still
needs substantial system RAM for the speech models; on a constrained-memory
host, stop other model/inference processes and free memory before retrying.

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

## Configure backend credentials

On a new machine, create a local `.env` from the template:

```powershell
cd D:\BlockTxm_MultiMeeting
Copy-Item backend\.env.example backend\.env
notepad backend\.env
```

Replace every placeholder with the real Zoho/Brain upstream Auth0 credentials,
gateway endpoint, and Hugging Face values provided by your organization. The
separate `MEETINGIQ_LOGIN_*` and `MEETINGIQ_AUTH_SIGNING_KEY` settings are for
production app login only; local development uses the explicit loopback-only
bypass. Use an HTTPS gateway URL. Do not share or upload `.env` or the legacy
local `backend\env` credentials file. `backend\.env.example` is the shareable template and
contains placeholders only.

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
python -m pip install -r backend\requirements.txt
```

Install Node.js 20.19+ or 22.12+, FFmpeg, and Ollama separately. Tesseract is
only needed for the optional separate identity workflow; the active hybrid
pipeline uses PaddleOCR from its dedicated environment.

### 2. Configure API credentials

```powershell
Copy-Item backend\.env.example backend\.env
notepad backend\.env
```

Enter the organization-issued Zoho/Brain API Auth0 client credentials,
endpoint, Hugging Face token, and related settings. These are upstream API
credentials and are separate from MeetingIQ's production username/password
login. Never commit or upload `.env` or the legacy `env` file.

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

With no arguments, `main.py` runs continuous ingestion: it processes all
currently pending meetings, then checks Zoho for new recordings every three
hours while the current batch is running. To run a
one-time batch instead, pass an explicit option such as `--limit 1`.
`main.py` runs the complete active pipeline in
`backend/zoho_hybrid_pipeline/pipeline.py`. Use `--limit`, `--limit all`, or
`--recording-id` to choose recordings in a one-time run:

```powershell
python main.py --limit 3
python main.py --recording-id "REPLACE_WITH_RECORDING_ID"
```

`python main.py --watch` explicitly starts the same continuous ingestion mode.
It processes all currently pending recordings immediately. A background
inventory monitor checks Zoho every three hours even while a recording is
processing; newly detected recordings are picked up by the single worker after
the current cycle. Completed recordings are skipped on later cycles.
Download failures are deferred and the pipeline moves on to other pending
recordings; they become eligible for retry after three hours. Keep this process
running; press Ctrl+C to stop it. Failed cycles are logged and retried at the
next poll. The worker processes recordings returned by the configured
inventory endpoint; if that endpoint returns paginated results, pagination
must be added before claiming complete inventory coverage.

### Zoho transcript fast path

Before video processing, the worker checks the Zoho inventory for meetings
marked `isTranscriptGenerated: true`. It fetches those transcripts without
downloading video, normalizes them into searchable passages, creates embeddings
with the existing sentence-transformer model, and publishes them to PostgreSQL.
Those passages are available to both single-meeting and global chat while the
same worker continues the slower video transcription and diarization stages. A
transcript fetch or publication error is logged and does not stop video
processing.

When diarization and final indexing finish, the worker replaces the
provisional passages and embeddings with the final transcript in one PostgreSQL
transaction. The chat API checks the stored transcript version and reloads the
selected meeting after that cutover, so later questions use the final speaker
and timestamp evidence. Global retrieval also uses the current PostgreSQL
transcript version for each meeting. Missing Zoho timestamps remain unknown;
the pipeline does not invent a timezone or speaker identity. Existing SQLite
prototype data is not automatically migrated; the worker fetches eligible
transcripts from Zoho on its next run.

To reprocess the current Zoho inventory from scratch, stop any
running pipeline with Ctrl+C, then run `python main.py --full-refresh`. This
clears matching local workspaces and generated checkpoints, marks saved Zoho
meetings pending, and starts continuous processing. It downloads fresh video
copies from Zoho and replaces matching R2 source objects. New transcripts and
embeddings replace the old database content when each recording completes.
Manual uploads are queued in PostgreSQL for the GPU worker; their source objects
remain in R2 during retries and are deleted after successful or terminally
skipped processing, or after the final failed attempt. Generated artifacts
remain in R2.

For each selected recording:

1. `fetch_meetings.py` obtains an Auth0 token and loads the Zoho inventory.
2. The hybrid pipeline skips complete database records, downloads fresh MP4s
   from Zoho, uploads them to R2, then processes the R2 copy. A retry may
   reuse R2 after its Zoho download stage was verified.
3. FFmpeg extracts mono 16 kHz WAV audio.
4. `backend/whisperx_full_diarization/run_pipeline.py` creates a timestamped
   transcription and Pyannote diarization JSON.
5. `backend/Zoho_ASD_Test/webcamONOFF/run_pipeline.py` consumes that JSON and matches
   diarization turns with TalkNet, OCR, and webcam-off evidence.
6. The pipeline validates the timestamp/speaker alignment and writes the clean
   named transcript and searchable passages.
7. SentenceTransformer creates normalized vectors for those passages.
8. The FastAPI backend retrieves the top passages using semantic and keyword
   search, then asks Ollama to generate an answer from the cited evidence.
9. Temporary audio, processing files, and the worker's local MP4 copy are
   cleaned after each attempt. The source MP4 stays in R2 during processing;
   failed Zoho attempts delete it and download it again on retry, while manual
   uploads retain it for queued retries. It is deleted after success, a
   terminal skip, or the final failed manual attempt. Generated
   JSON/embedding artifact files stay in R2; searchable transcript segments
   and vectors stay in PostgreSQL. Existing Cloudinary videos remain
   supported for older records.

Embeddings are generated during ingestion; Ollama is used later for answer
generation, not for transcription, diarization, or embedding.

Temporary in-progress source video objects use this R2 key:

```text
<R2_VIDEO_PREFIX>\<recording-id>\original.mp4
```

PostgreSQL stores meeting rows, transcript segments, embeddings, and JSON
artifacts. The canonical WhisperX diarization is kept separately from the clean
named transcript so the evidence sources can be inspected independently.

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
Set-Location backend
python -m uvicorn app:app --host 127.0.0.1 --port 8001 --reload
```

Wait for `Application startup complete.` The backend discovers chat-ready
recordings from PostgreSQL, with legacy local recording folders as a fallback.

The backend call sequence is:

1. `backend/app.py` creates the FastAPI application.
2. `backend/app.py` discovers processed recordings from both supported data roots.
3. It loads a selected meeting for focused chat, or searches each ready
   meeting's vectors and keyword index for global chat.
4. For global overview questions, `/api/chat` shows one representative,
   extractive transcript excerpt per ready meeting rather than paraphrasing
   every meeting together. Other global questions retrieve the highest-ranked
   evidence passages.
5. `/api/chat` sends retrieved transcript evidence to the local Ollama chat API
   and validates citations against those turns. It abstains on supported
   question forms such as a budget or amount request when the retrieved
   evidence does not mention that target.
6. Choosing **Deep dive** for a matched meeting keeps the same conversation
   history and scopes follow-up questions to that meeting. **Back to all
   meetings** returns to global search without replacing the conversation.
7. Evidence moments retain their timestamps and meeting context so users can
   review the source; answer prose omits timestamps and speaker labels unless
   the question asks for them.

**Terminal 2 — React frontend**

```powershell
cd D:\BlockTxm_MultiMeeting\frontend
npm.cmd run dev -- --host 127.0.0.1
```

Open the local URL printed by Vite, normally
`http://127.0.0.1:5173`. Use **All meetings** to search globally, upload an MP4
from **Videos**, or select a ready video for meeting-specific chat. Global
answers show matching meetings and transcript moments; choose **Deep dive** to
ask meeting-specific follow-ups without discarding the global answer.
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

The first processing cycle starts immediately. A separate inventory monitor
checks Zoho every three hours while the single worker processes recordings.
Chat can use a recording only after the pipeline reports `READY FOR CHAT` and
the meeting is stored with `processed` status in PostgreSQL. The frontend
refreshes the meeting list periodically, so ready recordings appear without
restarting the app. Run only one GPU worker unless a shared job queue and
distributed worker lock have been configured.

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
python -m py_compile backend\app.py
python -m pytest
```

The standalone Zoho ASD subproject uses its own dependency environment. Run its
suite from that folder:

```powershell
cd D:\BlockTxm_MultiMeeting\backend\Zoho_ASD_Test
.\.venv-talknet\Scripts\python.exe -m unittest discover -s tests -v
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
| `main.py` | Root compatibility launcher to the backend ingestion pipeline. |
| `backend/fetch_meetings.py` | Auth0 authentication and Zoho/Brain API recording inventory operations. |
| `backend/zoho_hybrid_pipeline/pipeline.py` | Main Zoho download, audio, diarization, webcamONOFF, transcript, embedding, manifest, and log orchestration. |
| `backend/zoho_hybrid_pipeline/urllib_downloader.py` | Resumable authenticated recording download transport. |
| `backend/auto_main.py` | Shared searchable-passage embedding helper and retained legacy utilities. |
| `backend/local_recording.py` | MP4 upload validation, processing job tracking, and selected-Zoho pipeline routing. |
| `backend/whisperx_full_diarization/run_pipeline.py` | WhisperX alignment/transcription and Pyannote speaker diarization. |
| `backend/Zoho_ASD_Test/webcamONOFF/` | Active hybrid runner: timed audio diarization input, TalkNet/OCR, webcam-off fallback, and evidence merge. |
| `backend/Zoho_ASD_Test/TalkNetUse/` | Active adapters called by the hybrid runner; omit unused experiments when preparing a source-only release. |
| `backend/Zoho_ASD_Test/model/fast-asd/talknet/` | TalkNet/S3FD inference source and license; model checkpoint files are downloaded separately. |
| `backend/Zoho_ASD_Test/webcamoff/` | Active webcam-off participant-state/OCR fallback. |
| `backend/requirements-hybrid.txt` | Dependencies for the TalkNet/PaddleOCR environment. |
| `backend/speaker_identification/pipeline.py` | Optional MP4 identity post-processing and evidence aggregation. |
| `backend/speaker_identification/video_sync.py` | FFprobe/PyAV timing, stream-offset calculation, and lazy frame decoding. |
| `backend/speaker_identification/participant_detector.py` | YuNet face/localization model. It does not recognize identities. |
| `backend/speaker_identification/participant_tracker.py` | Short-gap spatial tracking of face boxes. |
| `backend/speaker_identification/mouth_motion_analyzer.py` | Candidate-only mouth-region optical-flow evidence. |
| `backend/speaker_identification/participant_ocr.py` | Tesseract full-frame OCR and Zoom name-strip OCR. |
| `backend/speaker_identification/layout_classifier.py` | Participant sidebar, tile, browser chrome, and shared-screen layout classification. |
| `backend/speaker_identification/participant_ui_detector.py` | Meeting active-border/tile detection and participant-name evidence. |
| `backend/speaker_identification/speaker_ui_matcher.py` | Matches UI evidence to Pyannote turns and reconciles OCR name variants. |
| `backend/speaker_identification/identity_resolver.py` | Applies trusted mappings and fail-closed verified/unverified/unknown rules. |
| `backend/speaker_identification/schemas.py` | Creates additive identified transcripts and clean speaker-turn JSON. |
| `backend/speaker_identification/manual_identity_store.py` | Validates human-reviewed speaker name mappings. |
| `backend/speaker_identification/device_manager.py` | CUDA/CPU component device reporting and fallback policy. |
| `backend/app.py` | FastAPI routes, recording discovery, retrieval, Ollama generation, citations, and identity display gating. |
| `backend/speaker_identification/` | Identity-review code imported by the backend; separate from the primary hybrid name-evidence stage. |
| `backend/project_config.py` | Environment configuration, data paths, and FFmpeg discovery. |
| `backend/tests/`, `backend/zoho_hybrid_pipeline/tests/` | Backend, API, and pipeline regression coverage. |
| `frontend/src/main.jsx` | React application entry point. |
| `frontend/src/App.jsx` | Meeting selection, chat, summaries, decisions, action items, and evidence UI. |
| `frontend/src/App.css` | Meeting, chat, source-card, and responsive interface styles. |
| `frontend/src/speakerLabel.test.js` | Tests real-name display only for verified identities. |
| `PROJECT_GUIDE.md` | End-to-end architecture and generated-artifact reference. |
| `backend/requirements.txt` | Backend and WhisperX/Pyannote dependencies. |
| `frontend/package.json` / `frontend/package-lock.json` | Frontend commands and reproducible npm dependency versions. |
| `README.md` | Installation and complete start/run reference. |

## Data, credentials, and sharing

- `data/`, model caches, and downloaded weights are generated/local and should
  not be uploaded with source.
- `backend/.env` may contain secrets; keep it local and never share it.
- `backend/.env.example` is a placeholder template and can be shared.
- `frontend/.env` may contain only public frontend values such as
  `VITE_API_BASE_URL`; never put credentials in frontend environment variables.
- `frontend/node_modules/`, `frontend/dist/`, `.venv/`, caches, and Python
  `__pycache__/` folders are regenerated from the setup steps above.
- The project `.gitignore` excludes these local/generated files. Check the
  WorkDrive upload selection separately; WorkDrive may not apply `.gitignore`.

See [PROJECT_GUIDE.md](./PROJECT_GUIDE.md) for the architecture and file/folder
responsibilities.
