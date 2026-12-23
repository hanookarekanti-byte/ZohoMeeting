# Transcript fast path

This folder contains both the original SQLite prototype and the PostgreSQL
ingestion service now called by the Zoho video worker. The SQLite commands
below remain isolated demonstrations; they do not populate the application's
PostgreSQL database.

## Integrated PostgreSQL workflow

`postgres_ingest.py` fetches only recordings Zoho marks
`isTranscriptGenerated: true`. It normalizes the response, splits long turns
into searchable passages, embeds them with the application's existing
SentenceTransformer model, and publishes transcript passages and vectors to
PostgreSQL before video processing begins. Single-meeting chat can use this
provisional transcript while the worker continues transcription and
diarization. The worker does not download the video a second time for this
fast path.

After final diarization and indexing, the existing pipeline replaces the
provisional passages, embeddings, and transcript state in one PostgreSQL
transaction. The chat API checks the stored transcript version and reloads a
selected database meeting after the replacement. Global retrieval also uses
the current PostgreSQL transcript for each meeting, including provisional
transcripts. Missing transcript times and speaker identities are left unknown
rather than inferred.

The worker performs this automatically on its next run. Local SQLite records
created by the old prototype are not automatically copied to PostgreSQL; the
worker fetches eligible transcripts directly from Zoho. This integration is
covered by mocked PostgreSQL and pipeline tests, but has not been exercised
against the configured live PostgreSQL database.

Run the focused checks from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  .\transcriptImplementation\test_prototype.py `
  .\transcriptImplementation\test_postgres_ingest.py -q
```

## What it demonstrates

- A recording can be marked as processing and publish a provisional transcript.
- Chat-style evidence retrieval reads the currently active transcript while
  processing continues.
- A complete final transcript is written as a separate version, then becomes
  active in the same SQLite transaction that marks processing complete.
- If the final write fails, the transaction rolls back and the provisional
  version remains active.
- Relative recording timestamps and known speakers are retained. The prototype
  does not invent a speaker or a timezone when those values are absent.

## Run the synthetic flow

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe .\transcriptImplementation\prototype.py demo
.\.venv\Scripts\python.exe -m pytest .\transcriptImplementation\test_prototype.py -q
```

The demo prints a synthetic transcript before and after the final-version
switch. It creates its database in a temporary directory.

## Try a supplied transcript payload

The isolated importer accepts JSON or plain text. JSON should contain a list
such as `segments`, `utterances`, `transcript`, `transcription`, `conversation`,
or a nested `data` object. Segment text and optional numeric/`HH:MM:SS`
timestamps and speaker labels are normalized.

```powershell
.\.venv\Scripts\python.exe .\transcriptImplementation\prototype.py ingest `
  --recording-id sample-recording `
  --kind provisional `
  --input .\transcriptImplementation\fixtures\provisional.json
```

The default database is `transcriptImplementation\runtime\transcripts.sqlite3`.
Use `--db` to choose another local path. Do not point it at the production
database.

## Fetch already-generated Zoho transcripts

The optional command below uses the repository's existing Auth0 client
credentials and Brain–Zoho gateway settings from the user's local environment.
It counts the inventory entries already marked `isTranscriptGenerated: true`,
then fetches only those transcripts. It never downloads any video or
prints the access token or raw transcript response. The response is held in a
short-lived temporary directory for normalization; normalized turns are stored
in this prototype's local SQLite database.

```powershell
.\.venv\Scripts\python.exe .\transcriptImplementation\prototype.py fetch-zoho --all-generated
```

The inventory and transcript requests use the repository's existing Zoho
gateway/transcript-download logic. Per-recording failures (including
unsupported payload formats) are reported and do not prevent attempting the
other generated transcripts. The live run fetched 13 of 14 generated
transcripts; the remaining request returned HTTP 502 twice. Review field
mappings before production use. Retry one failed ID without downloading the
other transcripts:

```powershell
.\.venv\Scripts\python.exe .\transcriptImplementation\prototype.py fetch-zoho `
  --recording-id YOUR_ZOHO_RECORDING_ID
```

## SQLite prototype limits

The example fixtures are synthetic and do **not** establish the full Zoho
transcript response schema. Live responses for 13 meetings were normalized,
but their field mappings still require review; XML and audio/video
transcription are not implemented here.
The `search` helper is a small lexical demonstration, not production vector
retrieval or an LLM chat implementation. Its local fetch/ingest commands do
not invoke the integrated PostgreSQL service.
