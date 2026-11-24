# Speaker Identity Setup

## Current status

The optional identity CLI writes separate speaker sidecars for an existing
recording folder. Earlier identity passes on three real recordings predate the
current evidence policy and are not post-change validation. In particular,
the prior `SPEAKER_04` → Benjamin Piscoya result came from two frames in one
continuous turn and is insufficient under the distinct-turn rule.

The Phase 2 implementation passed 59 focused speaker-identity tests and all
96 Python tests. A bounded identity-only run on recording
`36dc1b9dbe2d03e0712bc6f5f02d8b3413acb2fcc25ffbb76ad60a0923576a79` sampled
5 of 164 turns: 53 of 53 requested frames decoded, with 4,596 OCR observations,
127 participant-region name-candidate observations, 13 spatial face tracks,
and 11 display-tile IDs. Twenty sampled frames remained `unknown` layout.
There were no valid active-speaker events, 3 turn-to-face-track candidates,
and 0 VERIFIED / 0 UNVERIFIED / 6 UNKNOWN identities. Synchronization was
reported reliable and the pipeline reported no processing errors. This is
functional validation on a limited sample, not a full-recording evaluation or
an identity-accuracy measurement; 159 turn intervals were explicitly skipped.

The previous visual audit sampled 384 frames and recorded 46,141 OCR
observations, all with `layout: unknown`, and one active-indicator detection
at 702.801 seconds. A new diagnostic of that preserved frame classified the
indicator-like pixels as browser chrome and rejected them; it produced no
valid active-speaker event. The previous and new OCR totals use different
sampling runs and are not a like-for-like benchmark. The bounded Phase 2 run
did not include 702.801 seconds.

The frontend now supports browser MP4 uploads and a configured server-side test
path. Local videos receive a separate `local_<sha256>` recording ID and use the
existing transcription, diarization, searchable-passage, embedding, and
identity-sidecar pipeline. Processing runs as a background job so the upload
request does not wait for full transcription.

An invalid local video falls back only to the explicitly selected Zoho
recording ID; the app never chooses another/next Zoho recording. If no Zoho
recording is selected, or the selected entry is itself local, the validation
error is returned instead. Uploads are limited to 1 GiB and must contain both
audio and video streams. Job status is held in memory and is lost if the
backend restarts while processing.

The optional candidate pipeline uses face localization, spatial-only tracking,
optical-flow mouth-region evidence, displayed-label OCR, and Zoho UI
observations. Only a visible Zoho active-speaker indicator synchronized with a
non-overlapping diarized turn can contribute automatic identity evidence.
Global UI-derived verification requires matching name/indicator evidence in
at least two distinct turns; multiple frames within one turn count as one
event. This is a conservative evidence rule, not a calibrated accuracy
threshold.

OCR is now annotated by a conservative, frame-relative UI layout classifier.
It can identify a browser-like top band, repeated participant name rows near a
frame edge, participant video tiles with aligned face/name geometry, and the
remaining shared-screen content area. It does not depend on one recording's
pixel coordinates. Labels outside a recognized participant region retain
their OCR text and region metadata for diagnostics but are not exposed as
participant-name candidates. If the visual/text geometry is insufficient, the
layout and region remain `unknown`; this classifier is heuristic and has not
been calibrated across Zoho versions, themes, or all meeting layouts.

An active-speaker indicator is accepted only when its detected green-bar
bounding box is fully inside a region-classified participant tile with a
participant tile ID. Similar pixels near browser chrome, shared-screen text,
or a label without a tile association are recorded as rejected diagnostics,
not active-speaker events. Mic and camera icons remain diagnostic only.
Participant names remain OCR candidates until independently associated with
timestamped speaker evidence.

Identity sampling targets the start, midpoint, and end of selected diarized
intervals, with denser samples around interval boundaries. The default target
interval is 1 second and the default transition window is 0.75 seconds, using
approximately 0.5-second spacing in those windows. The CLI exposes
`--sampling-interval-seconds` and `--transition-window-seconds`. The generated
evidence sidecar records requested/decoded timestamps, skipped turns and
frames, and per-turn sampling counts. This is sparse frame sampling, not
continuous video coverage.

In the additive `identified_transcript.json`, verified identities may be
shown on every turn for their speaker. Unverified speaker-level OCR candidates
remain in `speaker_map.json`; they are not copied as direct turn evidence onto
unmatched turns. A turn's `speaker_identity.evidence_scope` distinguishes
`turn`, `speaker`, and `none`, and `turn_evidence_ids` are limited to evidence
directly matched to that turn.

Microphone and camera states are diagnostic only. An open microphone is not
evidence that its owner is speaking, and camera-icon position/state is never
used to infer microphone state. OCR is a candidate transcription of visible
text, not proof of identity; OCR alone cannot verify a participant. Human
confirmations and trusted first-party mappings remain supported. Overlapping,
unsynchronized, missing, or contradictory automatic evidence abstains.
Camera-off participants cannot be identified from a mixed audio track alone
without independent evidence such as a synchronized Zoho active-speaker
indicator, trusted participant mapping, or human confirmation. The pipeline
does not use face recognition, face embeddings, or voiceprints. TalkNet and
SyncNet have not been installed or benchmarked.

## Prerequisites

- Project Python 3.11 virtual environment and packages from `requirements.txt`.
- `python-multipart` from `requirements.txt` for FastAPI multipart uploads.
- Tesseract 5 with English language data. The verified installation in this
  workspace is:

  ```powershell
  $env:ZOHOMEETINGIQ_TESSERACT_CMD = 'C:\Program Files\Tesseract-OCR\tesseract.exe'
  & $env:ZOHOMEETINGIQ_TESSERACT_CMD --version
  & $env:ZOHOMEETINGIQ_TESSERACT_CMD --list-langs
  ```

- Download the small, SHA-256-verified YuNet localization model once:

  ```powershell
  python -m speaker_identification.download_yunet
  ```

  This downloads the model to the local ZohoMeetingIQ cache. It does not install
  face recognition, TalkNet, SyncNet, or another large model.

## Local MP4 input

The chat frontend has an **Upload a local MP4** control. Uploading a valid
video starts the same `auto_main.process_recording` path as Zoho ingestion,
including WhisperX/Pyannote diarization and sentence-transformer embeddings.
The original uploaded MP4 is retained in its local recording folder.

For testing a server-side path instead of uploading from the browser, set
`ZOHOMEETINGIQ_LOCAL_VIDEO_PATH` in the backend environment and use **Process
configured local test video**. For example:

```powershell
$env:ZOHOMEETINGIQ_LOCAL_VIDEO_PATH = 'D:\path\to\meeting.mp4'
```

The local source must be a readable `.mp4` with audio and video streams and
must not exceed 1 GiB. If validation fails, the backend uses only the
explicitly selected non-local Zoho recording, if one was supplied. Otherwise
it returns the validation error. Processing status is polled through
`GET /api/local-recordings/jobs/{job_id}`; it is not persisted across backend
restarts.

## Required recording layout

The identity CLI expects the original video and a matching canonical transcript
under the same recording ID:

```text
data\recordings\<recording_id>\
    original.mp4
    transcripts\diarized_transcript.json
```

The transcript must be the actual transcript for that video and contain
non-empty speaker turns (`conversation`, timestamps, `speaker_id`, and word
alignment where available). Do not copy a transcript from another recording
or use an empty placeholder to make a run appear successful. The canonical
transcript is read-only; outputs are written separately to:

```text
data\recordings\<recording_id>\speaker_identification\
    speaker_map.json
    identity_evidence.json
    identified_transcript.json
    speaker_turns.json
```

`speaker_turns.json` is the clean, embedding-ready turn view derived from the
identified transcript. It joins only adjacent turns from the same speaker
when their gap is at most 1.2 seconds and neither turn overlaps speech. A
different speaker's interruption, a longer pause, or any overlap keeps turns
separate. It retains each source turn ID, word timestamps, source chunks,
timestamps, and text; the canonical transcript is not modified. The
`speaker_name` field is populated only for a `VERIFIED` identity and is `null`
otherwise. Embedding rebuilds use this sidecar when available and continue to
include internal speaker IDs for traceability.

## Run on an existing, validated recording

From the project root, after the exact matching transcript is available:

```powershell
python -m speaker_identification --recording-id '<recording_id>'
```

This command runs only the optional identity post-processing stage. It does
not download a Zoho meeting, extract audio, run WhisperX/Pyannote, or build
embeddings. The normal Zoho ingestion flow remains separate and continues to
use the existing application pipeline.

It samples up to 120 turns by default; `--max-turns` can be used to adjust the
sampling limit. Sampling can be adjusted without changing transcription,
diarization, or embeddings:

```powershell
python -m speaker_identification --recording-id '<recording_id>' `
  --output-dir 'D:\path\to\isolated\identity-output' `
  --sampling-interval-seconds 1.0 `
  --transition-window-seconds 0.75
```

The identity evidence sidecar reports discrete sampling coverage and does not
claim that uninspected gaps were analyzed.

## Confirming a speaker name

Do not treat an unmuted microphone or an OCR candidate as confirmation. After
manually verifying a clear, non-overlapping turn against the recording, create
`identity_confirmations.json` inside that recording's
`speaker_identification` directory. The `evidence_turn_ids` must be actual
turn IDs belonging to the stated speaker ID. Using two or more reviewed turns
is recommended when available.

Example format (replace the illustrative values only after review):

```json
{
  "schema_version": 1,
  "recording_id": "your-recording-id",
  "confirmations": [
    {
      "speaker_id": "SPEAKER_00",
      "participant_name": "Alex Example",
      "evidence_turn_ids": ["TURN_0001", "TURN_0024"]
    }
  ]
}
```

The identity pipeline loads this file automatically. It rejects a mismatched
recording ID, unknown speaker/turn IDs, evidence turns assigned to a different
speaker, overlapping evidence turns, and empty names. A confirmation applies
to all turns with that Pyannote speaker ID; the turn IDs are retained as
evidence. The original transcript and confirmation file are not overwritten.
After saving it, rerun the identity command above. `speaker_map.json` and
`identified_transcript.json` will then carry the human-confirmed name as
`VERIFIED`; the existing chat/API path already reads only verified mappings.

## Manual speaker identity sidecar API

The Manual Speaker Calibration API stores user-reviewed mappings separately
from both `identity_confirmations.json` and the canonical transcript:

```text
data\recordings\<meeting_id>\speaker_identification\manual_speaker_map.json
```

Here, `meeting_id` is the recording-folder ID returned by `GET /api/meetings`.
The sidecar also stores the exact SHA-256 of
`transcripts\diarized_transcript.json`; it does not rely on the transcript's
embedded `recording_id`, which may use a different ingestion-specific value.
Schema version 1 contains `meeting_id`, `transcript_sha256`,
`mapping_version`, `speaker_mappings`, `turn_overrides`, and
`correction_history`. Each mapping records participant ID/name, status,
verification method/time, reviewer, and evidence turn IDs.

Available routes:

```text
GET    /api/meetings/{meeting_id}/speaker-identities
GET    /api/meetings/{meeting_id}/speaker-identities/status
GET    /api/meetings/{meeting_id}/transcript-turns
PUT    /api/meetings/{meeting_id}/speaker-identities/speakers/{speaker_id}
PUT    /api/meetings/{meeting_id}/speaker-identities/turns/{turn_id}
DELETE /api/meetings/{meeting_id}/speaker-identities/speakers/{speaker_id}
DELETE /api/meetings/{meeting_id}/speaker-identities/turns/{turn_id}
POST   /api/meetings/{meeting_id}/speaker-identities/revalidate
```

Mutations include the current `expected_mapping_version` to prevent lost
updates. Deletes require explicit confirmation and a reason. `VERIFIED` is
reserved for a human-reviewed mapping; `UNVERIFIED` names remain candidates,
and `UNKNOWN` or absent mappings resolve to the original `SPEAKER_XX` label.
`SPEAKER_UNKNOWN` cannot be mapped globally, but an individually reviewed turn
may be overridden. A transcript hash mismatch makes the sidecar `STALE` and
disables automatic resolution until a user reviews and explicitly revalidates
it. While stale, users may explicitly correct or delete mappings; those edits
remain inapplicable until revalidation. Revalidation fails without changing the
sidecar if any remaining speaker, turn, or evidence references no longer match
the transcript.

This sidecar is consumed by the manual React review UI, but not yet by RAG
answers or citations. It does not update `speaker_map.json`,
`identified_transcript.json`, searchable passages, embeddings, or indexes.
The read-only `transcript-turns` endpoint returns the meeting's canonical turn
IDs, timestamps, speaker IDs, text, overlap flags, and transcript hash; it does
not expose filesystem paths or modify the transcript.

The backend has no meeting-specific media-streaming route or participant-roster
endpoint. The speaker review UI therefore asks the reviewer to select the
original recording from their device for local timestamp playback; it does not
upload the file or invent a media URL. Participant names must be checked against
the actual Zoho meeting roster by the reviewer; OCR candidates are not used as
a roster.

## Use verified names in embeddings and Ollama

New indexing runs include each speaker label in searchable passage text:
`SPEAKER_00 (Verified Name): ...` when a `VERIFIED` mapping exists, or
`SPEAKER_00: ...` otherwise. Candidate OCR names are never added. The Ollama
evidence context includes verified names alongside internal speaker IDs and
instructs the model to use names only when marked verified. User-facing
citations and source cards display the timestamp and verified name, or the
canonical diarization ID when identity is unresolved. API source fields retain
the speaker ID.

The canonical diarized transcript is never filtered or rewritten. Search still
uses the recorded conversation so important context is not lost; answer and
summary prompts prioritize substantive discussion, decisions, progress,
blockers, actions, deadlines, and open questions while omitting irrelevant
filler. Relevant speech from an unresolved speaker is not discarded merely
because the name is unknown; user-facing attribution retains its
`SPEAKER_XX` ID.

For an already indexed recording, first add and review its confirmation file,
then rebuild the identity sidecars, searchable passages, and embeddings with:

```powershell
python -m speaker_identification --recording-id '<recording_id>' --rebuild-embeddings
```

This updates only derived identity/search artifacts. It does not modify the
canonical diarized transcript or source MP4. If there is no verified mapping,
the rebuild includes speaker IDs only; it does not promote OCR candidates.

## Historical paired-recording results (before the current policy correction)

These counts and sidecars were produced before the distinct-turn verification
rule was implemented. They are historical processing results, not validation
of the corrected code. The corrected identity-only CLI has not yet been run on
these MP4s. The derived `speaker_turns.json` files retained all 249 and 211
source turns; no additional merges were needed.

| Recording ID | Turns | Identity map |
|---|---:|---|
| `901472b61fac3316cf425ff27dd17c72c48737d90cb75603d57ee14a5a34e9ff` | 249 | 0 VERIFIED; 5 UNVERIFIED; 7 UNKNOWN |
| `20b97702d0dbc34859c2b88687a991ba31dfb757c1f5cc4fea1ef610a9d57fd0` | 211 | 1 VERIFIED; 3 UNVERIFIED; 8 UNKNOWN |

For the second recording, green audio bars beside participant names were
detected at five sampled frames. Two samples matched `TURN_0064` /
`SPEAKER_04` to Benjamin Piscoya, but both were within the same continuous
turn. Under the corrected policy this is one speaking event, not repeated
cross-turn evidence, so the legacy UI mapping is rejected by the current
backend and passage-name loader. `SPEAKER_07` had one active-indicator sample;
that also does not establish a global identity.

Both searchable-passage and embedding sets were rebuilt from the refreshed
sidecars: 63 passages for the first recording and 54 for the second, each
with a normalized `384`-dimensional `float32` vector. Twelve passages in the
historical second-recording embedding set contain the label
`SPEAKER_04 (Benjamin Piscoya)`. These stored passages and vectors were not
rewritten by this policy update; retrieved context is reconstructed from the
canonical transcript and the filtered identity map.
The canonical transcript SHA-256 remained
`009de680d4f84c4acedcf187dc6a49bc46975bb30d86242f75af3f9a3723a89e`.

## Live Zoho-to-embedding test

On 2026-11-19, one Zoho recording with a non-empty original transcript was
downloaded and processed in an isolated output directory. The downloaded MP4
was 165,228,442 bytes. FFmpeg extracted a 48,116,472-byte WAV; WhisperX and
Pyannote generated 164 turns with 2,334 aligned words and five diarized
speakers. The clean-turn JSON accounted for all 164 source turns exactly
once. Embedding generation produced 35 passages and a finite `35 x 384`
vector matrix.

The initial identity pass falsely inferred an unmuted microphone from a
camera-off icon and proposed the OCR label Benjamin Piscoya for all six
speaker IDs. After tightening mic-state exclusivity and preventing open-mic
evidence from verifying names, the identity-only stage was rerun on all 151
sampled frames. It completed without errors in 573.161 seconds with reliable
audio/video synchronization. One Zoho active-speaker indicator was detected,
but OCR read its adjacent label as `th`; this was a single observation for
`SPEAKER_04` / `TURN_0065`, insufficient to verify a name. The refreshed map
contains 0 `VERIFIED`, 1 `UNVERIFIED`, and 5 `UNKNOWN` speakers. The generated
`speaker_turns.json` contains all 164 turns and has `speaker_name: null` on
every turn. Its canonical transcript hash remained
`1cb5566bf4086dc06daddba1ef037487e69ee3863f18dd0815ed413901ab1196`, and the
source MP4/WAV were preserved. Embeddings were not rebuilt; the existing 35
searchable passages and `35 x 384` embeddings remain unchanged.
`app.discover_recordings()` still marks it **Ready to chat**. No server was
started. The refreshed output is under
`data\recordings\36dc1b9dbe2d03e0712bc6f5f02d8b3413acb2fcc25ffbb76ad60a0923576a79\`.

Only `VERIFIED` names are presented as participant identities. Unresolved
speakers retain their canonical `SPEAKER_XX` IDs in API output, summaries,
citations, and source cards. The additive `identified_transcript.json`
preserves canonical turns and adds `speaker_name`, `identity_status`, and
`speaker_identity`. Original `diarized_transcript.json` files are read-only.

## Earlier isolated recording result (historical)

The supplied
`data\recordings\01_Meeting_1068403505_2026-11-06_17-57-52\original.mp4`
initially had no matching WAV or canonical diarized transcript. With
authorization, the existing WhisperX/Pyannote pipeline ran in a temporary
directory and produced 249 turns and 4,456 aligned words. The plain-text
`original_transcript.txt` and MP4 were not overwritten.

Identity processing decoded 106 frames, recorded 3,220 OCR observations and
211 optical-flow/motion observations, and completed without processing errors.
It returned 0 `VERIFIED`, 1 `UNVERIFIED`, and 11 `UNKNOWN` speaker entries.
The unverified candidate is not a factual name-to-speaker assignment. The
generated sidecars are stored at:

```text
data\recordings\01_Meeting_1068403505_2026-11-06_17-57-52\speaker_identification\
```

The generated diarized transcript was kept in the temporary validation
directory; no canonical `transcripts\diarized_transcript.json` was present or
created. See `tests\speaker_identity_validation_report.md` for measured
results and limitations. Do not claim speaker-identification accuracy without
trusted mapping or manually labeled ground truth.
