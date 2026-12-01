# ZohoMeetingIQ Project Guide

This guide describes the main components of the ZohoMeetingIQ Multi-Meeting
Assistant, what each is used for, and which files participate in the normal
workflow.

## End-to-end workflow

```text
Zoho/Brain API
  -> fetch_meetings.py (Auth0 token + recording inventory)
  -> main.py
  -> auto_main.py
       -> scripts/download_zoho_recording.py (download MP4)
       -> FFmpeg (extract WAV audio)
       -> whisperx_full_diarization/run_pipeline.py
            -> transcription, alignment, diarization, timestamped turns
       -> searchable_passages.json (chronological turn passages)
       -> SentenceTransformer (384-dimensional vectors)
  -> data/recordings/<recording_id>/
  -> app.py (FastAPI, hybrid retrieval, Ollama answers/extractions)
  -> frontend/ (React/Vite chat UI)
```

The main ingestion entry point is `main.py`. It invokes the shared processing
workflow in `auto_main.py`; it does not require the separate legacy transcript
and vectorization scripts.

`Zoho_ASD_Test/` is a separate work-in-progress audiovisual experiment. It is
not called by the root `main.py` or `auto_main.py`, and its outputs do not feed
the current backend or frontend. The active canonical diarization remains
audio-based WhisperX/Pyannote; the optional root `speaker_identification/`
package is a distinct post-processing path. See
[Zoho_ASD_Test/PROJECT_GUIDE.md](./Zoho_ASD_Test/PROJECT_GUIDE.md) for the
experimental pipeline and its file-by-file inventory.

## Root files

| File/folder | Purpose |
|---|---|
| `main.py` | One-shot entry point for processing pending API recordings. Its `PROCESS_LIMIT` controls how many are processed per run. |
| `auto_main.py` | Orchestrates API inventory, recording download, audio extraction, WhisperX, searchable passages, embedding creation, state tracking, and temporary media cleanup. |
| `fetch_meetings.py` | Auth0 client-credentials authentication and retrieval of the Zoho/Brain recording inventory. Used by `auto_main.py`. |
| `project_config.py` | Loads local environment settings and selects data/cache directories and FFmpeg paths. |
| `app.py` | FastAPI application for meeting discovery/selection, hybrid transcript retrieval, citation validation, Ollama answers, full-meeting summaries, decisions, and action items. |
| `Zoho_ASD_Test/` | Isolated in-progress audiovisual speaker-identification experiment; not integrated into the active assistant. |
| `requirements.txt` | Python dependency list for ingestion and backend. |
| `.env.example` | Shareable settings template with placeholders. Copy to local `.env` and supply credentials privately. |
| `env` / `.env` | Local-only configuration files; may contain credentials and must not be uploaded. |
| `README.md` | Setup, configuration, ingestion, and run instructions. |
| `PROJECT_GUIDE.md` | This architecture and file-purpose reference. |
| `tests/` | Backend unit tests. Structured Ollama behavior is mocked in tests. |

## Ingestion and transcription

### `auto_main.py`

This is the active ingestion orchestrator. It retrieves API recordings,
skips already indexed items, downloads pending media, extracts audio, invokes
the diarization pipeline, creates transcript artifacts and embeddings, updates
`processed_recordings.json`, and removes temporary raw audio/video after
successful processing while retaining the original MP4 for optional identity
analysis and later reprocessing.

### `scripts/download_zoho_recording.py`

Downloads a selected recording from the gateway using authenticated,
validated byte-range requests. `auto_main.py` calls this when a required video
is not already present.

### `whisperx_full_diarization/run_pipeline.py`

The active transcription/diarization program called by `auto_main.py`. It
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

### Other scripts under `scripts/`

`transcribe_recording.py`, `transcribe_whisperx.py`,
`build_faiss_index.py`, `search_recordings.py`, `convert_structure.py`, and
`process_first_five.py` are standalone or older utilities, not required by the
current `main.py` → `auto_main.py` ingestion path. Use them only when
intentionally running their separate workflow.

Root `prepare_transcript.py` and `vectorize_transcript.py` are also standalone
tools with their own input/output path settings. The live ingestion path builds
searchable passages and embeddings from `auto_main.py`.

## Generated meeting data

For each recording, the normal ingestion flow creates:

| Artifact | Purpose |
|---|---|
| `transcripts/diarized_transcript.json` | Authoritative speaker turns with IDs, timestamps, text, and speaker labels. |
| `transcripts/searchable_passages.json` | Chronological groups of transcript turns used for semantic and keyword search. |
| `embeddings/embeddings.npy` | Normalized vector embedding for each searchable passage. |
| `embeddings/embedding_metadata.json` | Embedding model, dimensions, and passage metadata. |
| `speaker_identification/speaker_map.json` | Verified mappings plus unverified/unknown status and evidence; UI-derived mappings require distinct-turn support. |
| `speaker_identification/identity_evidence.json` | Timestamped visual/OCR/motion evidence, synchronization metadata, devices, and abstentions. |
| `speaker_identification/identified_transcript.json` | Additive transcript copy with identity status; original canonical transcript remains unchanged. |
| `data/processed_recordings.json` | Ingestion state: processed, unavailable, and failed recordings. |

These are generated under `data/recordings/<recording_id>/`. The live
application needs the transcript, passage, metadata, and vector files; deleting
the data directory removes processed meetings from chat. Processing the API
recordings again recreates these outputs.

The raw `original.mp4` is retained after ingestion so identity analysis can be
retried; temporary WAV and WhisperX intermediates are still cleaned up.

## Backend and retrieval

`app.py` loads a chat-ready recording and uses its stored embeddings for
semantic retrieval. It also builds a per-recording BM25 keyword index in
memory, fuses ranks with reciprocal rank fusion, reconstructs chronological
context from the diarized transcript, and validates turn citations. Summary,
decision, and action-item workflows operate on transcript chunks. Ollama
provides local language generation.

API endpoints used by the frontend:

| Endpoint | Purpose |
|---|---|
| `GET /` | Basic backend status. |
| `GET /api/health` | Health and currently loaded recording/model information. |
| `GET /api/meetings` | List discovered recordings and readiness. |
| `POST /api/select-recording` | Load a selected chat-ready recording. |
| `POST /api/chat` | Answer a question or route to summary/decision/action workflows. |

## Frontend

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
Source cards, citations, and relevant summary fields display verified names
only when justified; otherwise they retain the canonical diarization speaker
ID. Retrieval and transcript context continue to work when all names are
unresolved.

## Local/generated folders

| Path | Purpose | Share? |
|---|---|---|
| `.venv/` | Installed Python environment. Recreate from `requirements.txt`. | No |
| `frontend/node_modules/` | Installed frontend packages. Recreate with `npm ci`. | No |
| `frontend/dist/` | Vite production build output. Recreate with `npm run build`. | No |
| `data/` | Recordings and derived transcript/embedding data. | No |
| `models/`, `hf_cache/`, `data/_model_cache/` | Downloaded model weights/caches. Recreated on demand. | No |
| `temp/`, `whisperx_full_diarization/output/` | Temporary and pipeline runtime files. | No |
| `__pycache__/` | Python bytecode cache. | No |

Do not upload actual `env` or `.env` files to Zoho WorkDrive. Upload only source
and `.env.example`; follow the setup in `README.md` on the target machine.
