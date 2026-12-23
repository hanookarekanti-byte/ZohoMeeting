# ZohoMeetingIQ Project Guide

This guide describes the main components of the ZohoMeetingIQ Multi-Meeting
Assistant, what each is used for, and which files participate in the normal
workflow.

## End-to-end workflow

```text
Zoho/Brain API -> main.py -> backend/zoho_hybrid_pipeline/pipeline.py
  -> skip complete DB records; download pending Zoho MP4s and store/read via R2
  -> temporary processing workspace -> FFmpeg audio extraction
  -> WhisperX transcription/alignment + Pyannote timestamped diarization
  -> webcamONOFF TalkNet/OCR evidence, aligned to those timestamps
  -> clean named transcript -> searchable passages -> embeddings
  -> R2 source MP4 and JSON/embedding artifacts
  -> PostgreSQL meeting status, searchable passages, and vectors
  -> FastAPI retrieval (top-k semantic + keyword results) -> Ollama answer
  -> React/Vite frontend with meeting/time citations

Manual MP4 upload -> R2 multipart object -> temporary processing workspace
  -> existing diarization, clean transcript, and embedding stages
  -> R2 artifacts + PostgreSQL searchable passages and vectors
```

The root `main.py` launcher and selected-Zoho UI path both use the same
end-to-end `backend/zoho_hybrid_pipeline`. `backend/auto_main.py` remains a shared helper for passage
vectorization and legacy utilities; it is not the primary Zoho ingestion entry
point. Local uploads skip the Zoho inventory and download stages.

The active runtime depends on a small set of files under
`backend/Zoho_ASD_Test/`: the `webcamONOFF/` runner, selected `TalkNetUse/` modules,
TalkNet inference source and license, and `webcamoff/` fallback. Other
experimental scripts, test videos, generated outputs, and local models are not
part of the required application release.

## Application folders and entry points

| File/folder | Purpose |
|---|---|
| `main.py` | Root compatibility launcher to the backend CLI; no arguments starts continuous ingestion, while explicit selection options run a one-time batch. |
| `backend/` | FastAPI app, worker, dependencies, scripts, tests, and backend deployment configuration. |
| `backend/auto_main.py` | Shared searchable-passage embedding helper used by the hybrid pipeline; also retains legacy ingestion utilities. |
| `backend/local_recording.py` | Validates uploaded MP4s, queues R2-backed processing jobs, captures progress, and invokes selected-Zoho processing. |
| `backend/r2_store.py` | Uploads source MP4s and generated artifacts to Cloudflare R2, verifies objects, creates temporary processing files, and signs playback URLs. |
| `backend/zoho_hybrid_pipeline/pipeline.py` | Skips complete database records, downloads pending sources from Zoho into R2, then runs FFmpeg, WhisperX, webcamONOFF, transcript creation, passages, and embeddings. |
| `backend/zoho_hybrid_pipeline/urllib_downloader.py` | Downloads Zoho recordings using the pipeline's bounded, resumable HTTP transport. |
| `backend/fetch_meetings.py` | Auth0 client-credentials authentication and retrieval of the Zoho/Brain recording inventory. |
| `backend/project_config.py` | Loads backend environment settings and resolves local data/cache directories and FFmpeg paths relative to the repository. |
| `backend/app.py` | FastAPI application for meeting discovery/selection, hybrid transcript retrieval, citation validation, Ollama answers, full-meeting summaries, decisions, and action items. |
| `backend/Zoho_ASD_Test/webcamONOFF/` | Active timestamp-aware hybrid diarization and identity orchestration. |
| `backend/Zoho_ASD_Test/TalkNetUse/` | Active TalkNet/OCR adapters used by the webcam-on/off runner; only imported modules are runtime source. |
| `backend/Zoho_ASD_Test/model/fast-asd/talknet/` | Licensed TalkNet/S3FD inference source; checkpoint files are separately downloaded and ignored by Git. |
| `backend/Zoho_ASD_Test/webcamoff/` | OCR and webcam-off evidence fallback for turns not resolved by TalkNet. |
| `backend/requirements.txt` | Python dependency list for the backend and WhisperX pipeline. |
| `backend/requirements-hybrid.txt` | Python dependency list for the isolated TalkNet/PaddleOCR hybrid stage. |
| `backend/.env.example` | Shareable backend settings template with placeholders. Copy to `backend/.env` and supply credentials privately. |
| `backend/env` / `backend/.env` | Local-only backend configuration files; may contain credentials and must not be uploaded. |
| `frontend/.env.example` | Public frontend configuration template; `VITE_API_BASE_URL` is the deployed API origin, not a place for secrets. |
| `README.md` | Setup, configuration, ingestion, and run instructions. |
| `PROJECT_GUIDE.md` | This architecture and file-purpose reference. |
| `backend/tests/` | Backend unit tests. Structured Ollama behavior is mocked in tests. |
| `frontend/` | React/Vite user interface. `frontend/.env` may define the public `VITE_API_BASE_URL`; never place secrets in frontend variables. |
| `backend/.env` | Private backend configuration, including database and service credentials. Create from `backend/.env.example`; do not commit it. |

## Ingestion and transcription

### `backend/zoho_hybrid_pipeline/pipeline.py`

The active ingestion orchestrator checks saved meeting status before doing
work. Completed meetings are skipped; new pending recordings are downloaded
from Zoho, uploaded to R2, and read back from R2 for processing. Retries may
reuse a verified R2 source from a previously completed download stage. The MP4
is materialized in a temporary processing workspace because FFmpeg and the
diarization tools need a seekable file. The diarization, transcript-cleaning,
passage, and embedding stages are unchanged. Source MP4s and generated
JSON/embedding artifacts remain in R2; searchable passages, vectors, and
meeting status are stored in PostgreSQL. Temporary source copies and
processing directories are cleaned after each processing attempt; verbose
worker output is held in an ephemeral log and recorded in PostgreSQL
`application_logs` without local absolute paths. New manual MP4 uploads use
the same R2 object storage and processing flow. Existing
Cloudinary recordings remain supported for playback and legacy processing.

Run `python main.py` in a dedicated terminal for continuous ingestion (or add
`--watch` explicitly). It processes the current pending inventory immediately
while a separate monitor checks Zoho every three hours. New recordings are
handled by the same worker after its current cycle; the monitor does not start
a second GPU job. Processed status and embeddings are kept in PostgreSQL so
completed meetings are skipped. The worker reads the inventory returned by
the configured API endpoint; confirm that endpoint includes all pages if its
results are paginated. The command holds a PostgreSQL session-level advisory
lock so a second ingestion process exits instead of starting duplicate work.
For production, run one worker under a host supervisor, use hosted PostgreSQL
and R2, and set `BRAIN_LOCAL_DATA_DIR` plus
`ZOHOMEETINGIQ_HYBRID_OUTPUT_ROOT` to a dedicated ephemeral scratch mount.
Source MP4s stay in R2 while processing and are deleted when the attempt
finishes, including failed attempts. Zoho retry attempts download again; a
failed manual upload must be uploaded again. Generated artifacts remain in R2.
Set `ZOHOMEETINGIQ_MODEL_CACHE_DIR` and `PADDLE_PDX_CACHE_HOME` to a different
persistent model-cache mount. The lock connection must use a direct/session
PostgreSQL endpoint rather than transaction pooling.

After stopping any running pipeline with Ctrl+C, `python main.py --full-refresh`
clears matching local workspaces and generated checkpoints, marks existing
Zoho meetings pending, and starts a fresh processing cycle. It downloads fresh
MP4s from Zoho and replaces their matching R2 objects. Manual uploads are left
untouched.

### `backend/auto_main.py`

The hybrid pipeline reuses `vectorize_searchable_passages()` from this module
to build normalized embeddings and their metadata. Its legacy full-download
workflow is not the root `main.py` path.

### `backend/zoho_hybrid_pipeline/urllib_downloader.py`

Downloads Zoho recordings using the pipeline's bounded, resumable HTTP
transport. This is separate from the legacy downloader under `backend/scripts/`.

### `backend/whisperx_full_diarization/run_pipeline.py`

The active transcription/diarization program called by the hybrid pipeline. It
processes audio in chunks, aligns timestamps, assigns speaker clusters, and
writes a final diarized conversation. Speaker IDs are diarization clusters,
not verified real-world identities.

### `backend/speaker_identification/`

Optional local post-processing that reads the retained MP4 and canonical
diarized transcript, then writes sidecars under
`data/recordings/<recording_id>/speaker_identification/`. YuNet locates faces
and provides five localization points (not identity features); optical flow
estimates candidate mouth-region motion; Tesseract reads visible platform
labels. Audio/video matching uses Pyannote turn times and measured stream
timestamps. Automatic UI identity requires a visible, synchronized Zoho
active-speaker indicator and matching OCR label in at least two distinct,
non-overlapping turns; multiple frames from one turn count as one event.
OCR alone is a candidate, while microphone and camera states are diagnostics
only. Camera-off participants cannot be identified from mixed audio without
independent evidence. First-party mappings and validated human confirmations
remain supported. No face recognition, face embeddings, or voiceprints are used.

### Other scripts under `backend/scripts/`

`transcribe_recording.py`, `transcribe_whisperx.py`,
`build_faiss_index.py`, `search_recordings.py`, `convert_structure.py`, and
`process_first_five.py` are standalone or older utilities, not required by the
current root `main.py` → `backend/auto_main.py` ingestion path. Use them only when
intentionally running their separate workflow.

`backend/prepare_transcript.py` and `backend/vectorize_transcript.py` are also standalone
tools with their own input/output path settings. The live ingestion path builds
searchable passages and embeddings from `backend/auto_main.py`.

## Generated meeting data

For each processed recording, the active flow creates:

| Artifact | Purpose |
|---|---|
| `manifest.json` | Recording source, stages, status, paths, errors, and timing for resumable processing. |
| `_whisperx/final_transcript.json` | Timestamped WhisperX/Pyannote transcript passed to the webcamONOFF runner. |
| `transcripts/diarization_named.json` | Clean final transcript with speaker-name evidence. |
| `transcripts/searchable_passages.json` | Chronological text passages used for semantic and keyword search. |
| `embeddings/embeddings.npy` | Normalized vector embedding for each searchable passage. |
| `embeddings/embedding_metadata.json` | Embedding model, dimensions, and passage metadata. |
The hybrid runner keeps its per-run `diarization.json` and other diagnostics
under the configured hybrid output scratch root, outside the per-recording
data directory.
Pipeline processing artifacts are generated under
`data/zoho_hybrid_pipeline/recordings/<recording_id>/` and cleaned after
processing. Source MP4s are stored in R2 until each processing attempt ends;
they are then deleted on success, terminal skip, or failure. Zoho retries
download again; failed manual uploads must be re-uploaded. Generated artifacts
remain in R2. The worker uses one temporary local copy while processing.
PostgreSQL is the source for chat transcripts, passages, metadata, and
embeddings.

## Backend and retrieval

`backend/app.py` loads a chat-ready recording from PostgreSQL for focused chat and uses stored
embeddings for semantic retrieval. It returns up to five evidence passages by
default. Global chat searches all ready recordings, fusing each meeting's
semantic and BM25 rankings with reciprocal rank fusion.
Both modes reconstruct chronological context from transcript turns and
validate citations. Global answers include meeting and timestamp details so
users can switch to a matching meeting. Summary, decision, and action-item
workflows operate on transcript chunks. Ollama provides local language
generation.

API endpoints used by the frontend:

| Endpoint | Purpose |
|---|---|
| `GET /` | Basic backend status. |
| `GET /api/health` | Health and currently loaded recording/model information. |
| `GET /api/meetings` | List discovered recordings and readiness. |
| `POST /api/select-recording` | Load a selected chat-ready recording. |
| `POST /api/local-recordings` | Validate an MP4 or queue the explicitly selected Zoho recording through the hybrid pipeline. |
| `GET /api/local-recordings/jobs/{job_id}` | Get processing status, completed stage milestones, percentage, and result/error. |
| `POST /api/chat` | Answer a question or route to summary/decision/action workflows. |

Set `scope` to `"global"` in `/api/chat` to search across all ready meetings;
the default `"meeting"` scope retains the focused-recording behavior.

## Frontend

The video library supports MP4 uploads and displays the current pipeline stage
and milestone-based percentage while processing. Once ready, uploaded videos
appear with the other meetings. **All meetings** mode searches across all
ready recordings; meeting selection keeps the existing focused-chat behavior.
Global results include matching meetings that can be opened for follow-up.
Conversation threads and meeting-title overrides are stored in browser
`localStorage`; a title override is sent with chat requests for display/context
only and never changes the shared transcript, meeting artifacts, or embeddings.
Deleting a conversation removes only that browser-local chat. This local
storage is isolated by browser profile, not by authenticated user; server-side
multi-user persistence will require authentication and a database migration.

| Path | Purpose |
|---|---|
| `frontend/src/App.jsx` | Meeting selection, chat requests, answer rendering, structured meeting results, and evidence display. |
| `frontend/src/App.css` | Application layout, chat, source cards, and responsive styling. |
| `frontend/src/index.css` | Global styles and root sizing. |
| `frontend/src/main.jsx` | React application bootstrap. |
| `frontend/package.json` | Frontend dependencies and Vite scripts. |
| `frontend/package-lock.json` | Locked frontend dependency versions; required for `npm ci`. |
| `frontend/vite.config.js` | Vite configuration. |

The frontend reads the public API origin from `VITE_API_BASE_URL`; use
`http://127.0.0.1:8001` for local development and the deployed HTTPS API origin
for production. Keep database and service credentials in `backend/.env`, never
in frontend variables.
Speaker identities continue to follow the verified-identity safeguards:
verified names are shown when supported, while diarization or hybrid transcript
labels are presented as readable labels rather than verified identities.
Internal speaker IDs remain available to associate transcript turns and
citations.

## Local/generated folders

| Path | Purpose | Share? |
|---|---|---|
| `.venv/` | Root Python environment. Recreate from `backend/requirements.txt`. | No |
| `frontend/node_modules/` | Installed frontend packages. Recreate with `npm ci`. | No |
| `frontend/dist/` | Vite production build output. Recreate with `npm run build`. | No |
| `data/` | Local development scratch and generated data. Production scratch is ephemeral; source MP4s are stored in R2 while processing. | No |
| `data/zoho_hybrid_pipeline/videos/` | Legacy local Zoho MP4 cache; new source videos are stored in R2. | No |
| `models/`, `hf_cache/`, `data/_model_cache/` | Downloaded model weights/caches. Keep the production cache on a persistent mount separate from scratch. | No |
| `temp/`, `backend/whisperx_full_diarization/output/` | Temporary and pipeline runtime files. | No |
| `__pycache__/` | Python bytecode cache. | No |

Do not upload actual backend `env` or `.env` files to Zoho WorkDrive. Upload
only source and the example templates; follow the setup in `README.md` on the
target machine. `frontend/.env` must contain public settings only.
