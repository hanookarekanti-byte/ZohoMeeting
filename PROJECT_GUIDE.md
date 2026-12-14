# ZohoMeetingIQ Project Guide

This guide describes the main components of the ZohoMeetingIQ Multi-Meeting
Assistant, what each is used for, and which files participate in the normal
workflow.

## End-to-end workflow

```text
Zoho/Brain API -> main.py -> zoho_hybrid_pipeline/pipeline.py
  -> download MP4 -> FFmpeg audio extraction
  -> WhisperX transcription/alignment + Pyannote timestamped diarization
  -> webcamONOFF TalkNet/OCR evidence, aligned to those timestamps
  -> clean named transcript -> searchable passages -> embeddings
  -> data/zoho_hybrid_pipeline/recordings/<recording_id>/
  -> FastAPI retrieval (top-k semantic + keyword results) -> Ollama answer
  -> React/Vite frontend with meeting/time citations

MP4 upload -> app.py / local_recording.py -> same hybrid processing stages
```

`main.py` and the selected-Zoho UI path both use the same end-to-end
`zoho_hybrid_pipeline`. `auto_main.py` remains a shared helper for passage
vectorization and legacy utilities; it is not the primary Zoho ingestion entry
point. Local uploads skip the Zoho inventory and download stages.

The active runtime depends on a small set of files currently stored beneath
`Zoho_ASD_Test/`: the `webcamONOFF/` runner, selected `TalkNetUse/` modules,
TalkNet inference source and license, and `webcamoff/` fallback. Other
experimental scripts, test videos, generated outputs, and local models are not
part of the required application release.

## Root files

| File/folder | Purpose |
|---|---|
| `main.py` | CLI entry point to the full pipeline; `--watch` drains pending Zoho recordings and polls every two hours. |
| `auto_main.py` | Shared searchable-passage embedding helper used by the hybrid pipeline; also retains legacy ingestion utilities. |
| `local_recording.py` | Validates uploaded MP4s, queues background jobs, captures pipeline progress, and invokes local or selected-Zoho processing. |
| `zoho_hybrid_pipeline/pipeline.py` | Orchestrates Zoho download, FFmpeg extraction, WhisperX, webcamONOFF, clean transcript creation, passages, embeddings, manifests, and logs. |
| `zoho_hybrid_pipeline/urllib_downloader.py` | Downloads Zoho recordings using the pipeline's bounded, resumable HTTP transport. |
| `fetch_meetings.py` | Auth0 client-credentials authentication and retrieval of the Zoho/Brain recording inventory. |
| `project_config.py` | Loads local environment settings and selects data/cache directories and FFmpeg paths. |
| `app.py` | FastAPI application for meeting discovery/selection, hybrid transcript retrieval, citation validation, Ollama answers, full-meeting summaries, decisions, and action items. |
| `Zoho_ASD_Test/webcamONOFF/` | Active timestamp-aware hybrid diarization and identity orchestration. |
| `Zoho_ASD_Test/TalkNetUse/` | Active TalkNet/OCR adapters used by the webcam-on/off runner; only imported modules are runtime source. |
| `Zoho_ASD_Test/model/fast-asd/talknet/` | Licensed TalkNet/S3FD inference source; checkpoint files are separately downloaded and ignored by Git. |
| `Zoho_ASD_Test/webcamoff/` | OCR and webcam-off evidence fallback for turns not resolved by TalkNet. |
| `requirements.txt` | Python dependency list for the backend and WhisperX pipeline. |
| `requirements-hybrid.txt` | Python dependency list for the isolated TalkNet/PaddleOCR hybrid stage. |
| `.env.example` | Shareable settings template with placeholders. Copy to local `.env` and supply credentials privately. |
| `env` / `.env` | Local-only configuration files; may contain credentials and must not be uploaded. |
| `README.md` | Setup, configuration, ingestion, and run instructions. |
| `PROJECT_GUIDE.md` | This architecture and file-purpose reference. |
| `tests/` | Backend unit tests. Structured Ollama behavior is mocked in tests. |

## Ingestion and transcription

### `zoho_hybrid_pipeline/pipeline.py`

The active ingestion orchestrator obtains the Zoho inventory, downloads a
recording, extracts audio, runs WhisperX/Pyannote, passes the timestamped
diarization JSON to the webcamONOFF stage, validates the resulting named turns,
and creates searchable passages and embeddings. Per-recording manifests and
logs record stage status and output paths. The original MP4 and final search
artifacts remain under `data/zoho_hybrid_pipeline/recordings/`.

Run `python main.py --watch` in a dedicated terminal for continuous ingestion.
It processes the current pending inventory immediately, sleeps for two hours
after each batch, and then checks Zoho again. Each processed meeting is recorded
by its Zoho ID and manifest so completed embeddings are not regenerated on every
poll. The worker reads the inventory returned by the configured API endpoint;
confirm that endpoint includes all pages if its results are paginated.

### `auto_main.py`

The hybrid pipeline reuses `vectorize_searchable_passages()` from this module
to build normalized embeddings and their metadata. Its legacy full-download
workflow is not the root `main.py` path.

### `zoho_hybrid_pipeline/urllib_downloader.py`

Downloads Zoho recordings using the pipeline's bounded, resumable HTTP
transport. This is separate from the legacy downloader under `scripts/`.

### `whisperx_full_diarization/run_pipeline.py`

The active transcription/diarization program called by the hybrid pipeline. It
processes audio in chunks, aligns timestamps, assigns speaker clusters, and
writes a final diarized conversation. Speaker IDs are diarization clusters,
not verified real-world identities.

### `speaker_identification/`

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

### Zoho download helper

`scripts/download_zoho_recording.py` is called by the active ingestion path
to download each selected recording. Standalone transcription, indexing, and
experimental utilities are intentionally excluded from the curated release.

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
under `Zoho_ASD_Test/webcamONOFF/output/`, outside the per-recording data
directory.
Zoho and local-upload artifacts are generated under
`data/zoho_hybrid_pipeline/recordings/<recording_id>/`. The live application
needs the clean transcript, passage, metadata, and vector files; deleting this
directory removes those meetings from chat. The original MP4 is retained for
review and reprocessing; temporary audio and intermediate files are cleaned.

## Backend and retrieval

`app.py` loads a chat-ready recording for focused chat and uses stored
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

The frontend currently targets the backend at `http://127.0.0.1:8000` and the
backend allows local Vite development origins.
Speaker identities continue to follow the verified-identity safeguards:
verified names are shown when supported, while diarization or hybrid transcript
labels are presented as readable labels rather than verified identities.
Internal speaker IDs remain available to associate transcript turns and
citations.

## Local/generated folders

| Path | Purpose | Share? |
|---|---|---|
| `.venv/` | Installed Python environment. Recreate from `requirements.txt`. | No |
| `frontend/node_modules/` | Installed frontend packages. Recreate with `npm ci`. | No |
| `frontend/dist/` | Vite production build output. Recreate with `npm run build`. | No |
| `data/` | Recordings and derived transcript/embedding data. | No |
| `data/zoho_hybrid_pipeline/` | Hybrid-pipeline recordings and derived artifacts, including local uploads. | No |
| `models/`, `hf_cache/`, `data/_model_cache/` | Downloaded model weights/caches. Recreated on demand. | No |
| `temp/`, `whisperx_full_diarization/output/` | Temporary and pipeline runtime files. | No |
| `__pycache__/` | Python bytecode cache. | No |

Do not upload actual `env` or `.env` files to Zoho WorkDrive. Upload only source
and `.env.example`; follow the setup in `README.md` on the target machine.
