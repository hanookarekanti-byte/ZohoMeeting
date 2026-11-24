# ZohoMeetingIQ Speaker Identity Design

**Status:** This file records the initial read-only investigation. The
implementation and environment state are documented in
[`docs/HARDWARE_AND_GPU_REPORT.md`](docs/HARDWARE_AND_GPU_REPORT.md) and
[`tests/speaker_identity_validation_report.md`](tests/speaker_identity_validation_report.md).
Current setup instructions are in
[`docs/SPEAKER_IDENTITY_SETUP.md`](docs/SPEAKER_IDENTITY_SETUP.md).
The implementation does not establish that automatic speaker identification
works; identity remains fail-closed without verified evidence.

## Executive summary

The current audio pipeline reliably supplies the system's speaker *cluster*
labels and turn times, but it does not identify a person. The Zoho integration
does not currently persist participant rosters or a speaker-to-participant
association. The downloaded Zoho transcript files inspected in this workspace
are plain text with no apparent speaker labels or timestamps.

Video provides a more promising, but incomplete, source: sampled MP4s include
composited meeting layouts with visible participant name labels, gallery tiles,
avatar tiles, and screen-sharing layouts. Some displayed portraits appear
static across widely separated samples. No reliable active-speaker indicator
or live mouth-motion signal was established. OCR can therefore discover
*candidate visible labels*, but cannot by itself prove which Pyannote speaker
they correspond to.

**Recommendation:** retain WhisperX and Pyannote, use local OCR to extract
display labels, use lightweight tile/layout tracking rather than person
identity tracking, and only mark a speaker `VERIFIED` when a trusted participant
source and repeated, unambiguous audio-video evidence (or explicit human
confirmation) support the association. For the observed static/avatar cases,
emit `UNVERIFIED` or `UNKNOWN`; do not infer a name. Do not add YOLO,
ByteTrack, face recognition, or a large active-speaker model in the first
implementation.

The implemented first pass uses OpenCV Zoo YuNet for face localization,
YuNet's five landmark points only to locate the mouth region, spatial-only
short-gap tracking, optical flow as an uncalibrated candidate signal, and
Tesseract for visible labels. TalkNet and SyncNet were not selected because
the current recordings lack matched non-empty diarized transcripts and
ground-truth labels; the model outputs therefore cannot be evaluated safely.
Automatic audiovisual verification remains disabled.

## 1. Evidence report: available identity sources

### Zoho inventory and recording metadata

- [`fetch_meetings.py`](fetch_meetings.py) authenticates and retrieves the
  configured recording inventory. It recursively finds recording lists and
  retains each inventory item as a dictionary, but its displayed fields are
  recording identifiers, title/topic, timing, duration, and transcription or
  summary flags. It does not interpret participant lists or map speakers.
- [`scripts/download_zoho_recording.py`](scripts/download_zoho_recording.py)
  downloads the video and optionally the original transcript. Its saved
  metadata contains recording information and transcript-download status/path,
  not a persisted attendee roster or speaker mapping.
- Existing local `metadata.json` files likewise contain no participant,
  attendee, speaker-name, or speaker-ID map fields.
- No recording-inventory response was available to inspect. No Zoho API
  request was made for this investigation. The actual API response schema,
  and whether it includes participants or participant IDs, therefore remain
  **unverified**. The current code's failure to use such fields does not prove
  that the upstream API lacks them.

**Conclusion:** Zoho metadata is a possible future corroborating source, but it
is not an available, verified mapping in the current local artifacts. A
participant roster alone would identify attendees, not which attendee produced
a Pyannote cluster.

### Original Zoho transcripts

Twelve local `original_transcript.txt` artifacts were checked structurally
without printing their contents. They appear to be unlabelled text: no
timestamp or speaker-label pattern was found. The downloader saves the file
but does not parse or align it with the diarized transcript.

**Conclusion:** these files do not currently provide a direct,
turn-to-participant mapping. A transcript with first-party speaker IDs or
speaker-timestamp labels would be useful if Zoho can provide one, but that
format was not found here.

### Existing diarized data

The canonical transcript contains `speaker_id` values such as
`SPEAKER_00`, times, text, overlap and word timings. The pipeline gets cluster
labels from Pyannote, assigns each aligned word to the diarization segment with
the greatest time overlap, and groups adjacent words into turns. It writes no
participant name, platform participant ID, or identity confidence.

The IDs are diarization clusters, not real-world identities. They must remain
available even if an additional identity artifact is added.

### Existing video and layouts

Read-only FFprobe inspection found **9 existing MP4s**, all 1920x1080 H.264
with AAC audio, ranging from about 10 to 42 minutes. Frames at 15%, 50%, and
85% of each file were inspected; selected examples were also reviewed at
full resolution.

Observed layouts include:

- gallery-style composite layouts with several named participant tiles;
- participant tiles represented by static portrait images or generic avatar
  placeholders;
- a large shared-screen area with a narrow participant strip;
- a large single participant tile in some samples;
- dark or avatar-only layouts at sampled times in some files.

Displayed names are readable in at least one full-resolution gallery example,
though names can be truncated or much smaller in a screen-share strip. The
same apparent portraits/layout persist across widely separated samples in some
recordings. A short frame-difference probe on one clip showed very low change
in the sampled tile regions; it did not establish live mouth motion. This is
evidence that profile images/static tiles occur, not proof that every recording
is static.

No timestamped active-speaker border, speaking indicator, or reliable tile
highlight was confirmed from the sampled frames. A static frame cannot verify
who was speaking.

### Audio/video timing

All 9 probed files report format, audio, and video stream start times of
`0.000000`. Stream durations differ by at most about 46 ms in these files.
This supports using the MP4 presentation timestamps as a common initial
timeline, but it is not a full synchronization validation. The implementation
should use stream presentation timestamps, store the measured offset, and
reject or lower confidence when timing checks fail; it should not assume frame
number equals time.

## 2. Evaluation of candidate approaches

| Approach | Fit to observed recordings | Decision |
|---|---|---|
| YOLO person detection | Detects people, not names or speaker identity. Small tiles, still portraits, avatars, and screen shares are poor reasons to add it. | **Do not add initially.** |
| ByteTrack/person tracking | Tracks boxes, not people. A tile can move, resize, disappear, or show a screen share; a tracker ID is not a participant ID. | **Do not add initially.** Track tile observations using labels and geometry instead. |
| OCR of participant names | Names are visibly rendered in some composited tiles. OCR can provide candidate display labels and bounding boxes. | **Recommended, locally, subject to approval.** |
| Mouth-motion active-speaker detection | Would help only for live, sufficiently large camera feeds. Static profile pictures and avatars provide no mouth motion. | **Not established for the current samples.** Reassess only if a representative video shows live motion. |
| Explicit active-speaker UI signal | Could provide strong time-local evidence if the UI visibly highlights the speaking tile and that behavior is repeatable. | **Not confirmed.** Do not treat a border or layout position as a signal until validated across speaking/non-speaking intervals. |
| Audio/video synchronization | The sampled containers begin at the same timestamp and have close audio/video durations. | **Use Pyannote times plus MP4 presentation timestamps; validate offset per file.** |
| Zoho participant metadata | The current client does not persist or map participant data; no upstream response schema was fetched. | **Investigate only after a sanitized API/schema sample is available.** A roster by itself is insufficient. |
| Face recognition | Would infer identity from facial appearance and is unnecessary for reading meeting labels. | **Never use.** No face embeddings, face matching, or external face API. |

### Minimum first-pass combination

1. Existing WhisperX/Pyannote turn times and speaker IDs.
2. FFmpeg frame sampling from the original MP4, using presentation timestamps.
3. Local Tesseract OCR to read displayed tile labels and return text boxes/OCR
   confidence.
4. Lightweight OpenCV/Pillow tile-region and layout tracking, keyed by
   repeated label text plus tile geometry—not face appearance.
5. A resolver that records evidence and returns `VERIFIED`, `UNVERIFIED`, or
   `UNKNOWN`; it must fail closed when no speaking signal is available.

This combination can collect candidate name evidence. It does **not** make
automatic speaker identification possible in a static/avatar-only video. In
those cases a trusted first-party speaker mapping or human review is required.

## 3. Proposed architecture

```text
                         Original MP4
                     /                  \
             audio stream             video stream
                 |                         |
       existing FFmpeg extraction       FFmpeg + PTS sampling
                 |                         |
       WhisperX ASR/alignment       layout/tile candidates
                 |                         |
       Pyannote speaker turns         OCR visible labels
        speaker_id + times          label + box + OCR score
                 |                         |
                 |             tile observations over time
                 |                         |
                 +------ synchronization / active evidence
                                  |
                      identity evidence records
                                  |
                first-party metadata / human review
                                  |
               identity_resolver.py (fail-closed)
                      /                 \
             speaker_map.json    identity_evidence.json
                      |
          identified_transcript.json
           (canonical turns copied,
          identity fields are additive)
                      |
             FastAPI → React/Vite
```

The identity stage should run after the canonical transcript is produced and
before the existing successful-processing cleanup deletes the temporary MP4.
It writes separate artifacts; it must never edit or replace
`transcripts/diarized_transcript.json`. If identity analysis fails, the
existing transcription/indexing result remains usable and all speakers remain
unmapped.

## 4. Matching and verification methodology

### Evidence collection

1. Read the canonical transcript and Pyannote turns; preserve the exact
   `speaker_id`, `start`, `end`, `turn_id`, and word timestamps.
2. Probe audio/video stream start times and durations. Derive time from MP4
   presentation timestamps and record the measured audio/video offset.
3. Sample frames at a low baseline rate and on layout changes. Run OCR on
   candidate participant-label regions. Keep only the relevant text, box,
   timestamp, and OCR score; do not persist face crops or full frames by
   default.
4. Associate a label with a tile only when its geometry/layout is sufficiently
   clear. Track tiles by exact repeated label and spatial continuity. A label
   change, truncated OCR, camera switch, screen share, or ambiguous association
   starts a new/uncertain observation.
5. For each non-overlapping Pyannote turn, look for a validated speaking
   signal at the corresponding video time:
   - a first-party active-speaker UI marker, **only after** testing proves what
     that marker means; or
   - repeated mouth-motion/activity correlation on a live camera tile, **only
     if** real moving video is present and the method passes a labelled test.
6. Corroborate an OCR label against an official participant ID/name only if a
   documented Zoho source becomes available. An OCR string is a displayed
   label, not proof of legal identity.
7. Resolve a speaker to a name only from sufficient independent evidence.
   Store candidate evidence separately from the verified mapping.

### Confidence and status policy

Do not treat Tesseract's raw confidence as a calibrated probability. Store
OCR confidence, number of observations, speaking intervals, overlap state,
time offset, and source provenance separately. Calibrate any aggregate
confidence on human-labelled examples before setting automatic thresholds.

- **VERIFIED:** either (a) a first-party source directly maps the speaker ID to
  the participant, or (b) a human reviewer confirms the mapping, or (c) a
  future validated audiovisual method satisfies all gates: exact roster
  corroboration, repeated high-quality OCR, repeated non-overlapping
  audio/video speaking correlation across separate turns, and a calibrated
  score with a clear margin over alternatives.
- **UNVERIFIED:** a plausible name/tile candidate exists, but it lacks
  authoritative correlation, has weak OCR, relies on only a few observations,
  or conflicts with another candidate. Do not use the candidate name in chat.
- **UNKNOWN:** no usable candidate exists, the participant is off-camera, the
  video is static/avatar-only, the speaker is overlapped, or the observations
  conflict. Use the existing speaker ID as the only identity.

As a proposed future automatic gate—not a measured result—require OCR of at
least 0.90 on several frames and an unambiguous match over at least three
separate, non-overlapping turns, with a calibrated audiovisual score and
winner margin established on a reviewed test set. Until that calibration
exists, only first-party direct mapping or human confirmation may produce
`VERIFIED`.

Specific handling:

- **Camera switching/reordered tiles:** track observations per time window;
  never carry a location-only identity through a layout change.
- **Multiple speakers:** exclude overlapping turns from automatic matching
  unless a separately validated active-speaker indicator resolves the overlap.
- **Screen sharing:** lower/withhold confidence when tiles are small, clipped,
  or absent; shared-screen activity is not a speaking signal.
- **Camera off/avatar/static image:** OCR may discover the displayed name, but
  there is no mouth-motion proof. Leave the speaker `UNKNOWN` or
  `UNVERIFIED`.
- **Join/leave:** record when a label is visible; do not assume presence outside
  the observed interval.
- **OCR errors:** never autocorrect a guessed name. Require exact corroboration
  or human review; otherwise retain the candidate as unverified or discard it.
- **Timestamp offset:** use actual PTS and a measured per-file offset. A
  failed/uncertain offset prevents automatic verification.

## 5. Proposed per-recording artifacts and JSON contracts

Store under:

```text
data/recordings/<recording_id>/speaker_identification/
    speaker_map.json
    identity_evidence.json
    identified_transcript.json
```

### `speaker_map.json`

```json
{
  "schema_version": 1,
  "recording_id": "<recording-id>",
  "speakers": {
    "SPEAKER_00": {
      "participant_id": null,
      "participant_name": null,
      "candidate_name": null,
      "identity_status": "UNKNOWN",
      "confidence": null,
      "evidence_ids": [],
      "evidence_source": [],
      "verification_method": null
    }
  }
}
```

`participant_name` is populated only for `VERIFIED`. A possible OCR result
belongs in `candidate_name` while unverified and is never exposed to answer
generation. `participant_id` remains null unless obtained from a trusted source.

### `identity_evidence.json`

```json
{
  "schema_version": 1,
  "recording_id": "<recording-id>",
  "audio_video_offset_ms": 0.0,
  "evidence": [
    {
      "evidence_id": "EVIDENCE_0001",
      "speaker_id": "SPEAKER_00",
      "participant_id": null,
      "participant_name": null,
      "candidate_name": null,
      "start_time": 12.0,
      "end_time": 14.5,
      "identity_status": "UNVERIFIED",
      "confidence": null,
      "evidence_source": ["video_ocr", "pyannote_turn"],
      "verification_method": null,
      "ocr_confidence": 0.0,
      "tile_bbox": [0, 0, 0, 0],
      "speaking_signal": "unavailable",
      "overlap": false,
      "notes": []
    }
  ]
}
```

Use actual measured values in production; the numbers above are placeholders,
not observations. Do not store raw video frames by default.

### `identified_transcript.json`

This is a derived, additive artifact. It copies the canonical top-level fields
and conversation turns, including all original timestamps, overlap flags,
source chunks, and word-level timestamps. Each copied turn gains an optional
identity object:

```json
{
  "turn_id": "TURN_0001",
  "speaker_id": "SPEAKER_00",
  "start": 10.1,
  "end": 12.3,
  "text": "<original transcript text>",
  "overlap": false,
  "source_chunks": ["chunk_000"],
  "words": [],
  "speaker_identity": {
    "participant_id": null,
    "participant_name": null,
    "identity_status": "UNKNOWN",
    "confidence": null,
    "evidence_ids": []
  }
}
```

The example's empty `words` list is illustrative only; actual word arrays are
copied unchanged. The source transcript path and preferably its SHA-256 should
be recorded in the derived artifact for provenance.

## 6. ZohoMeetingIQ integration

### Backend

After approval, `auto_main.py` would invoke the identity stage after transcript
generation and before its current temporary-media cleanup. It would pass the
recording ID, MP4 path, and canonical transcript path. Failure of this optional
stage must not invalidate transcript indexing or RAG.

`app.py` would optionally load `speaker_map.json` when a recording is selected.
The map is display metadata; passages and embeddings do not need rebuilding.
Add `participant_name`, `participant_id`, and `identity_status` to evidence
objects without removing `speaker_id`, `turn_id`, timestamps, or current
`sources`/`evidence` response keys. Chat prompts may use only
`identity_status == "VERIFIED"` names. Citations retain the stable ID, for
example `[00:04:34 | <verified name> | SPEAKER_00]`. Unverified candidates are
not sent as names to Ollama.

### Frontend

Add a speaker label and speaking timestamp to evidence/source and structured
result rendering:

- verified: `Verified participant name — SPEAKER_00`
- unverified: `Unverified participant — SPEAKER_00`
- unknown: `Unknown participant — SPEAKER_01`

Only the verified case displays a real name. Keep the ID visible, preserve the
existing timestamps and citation links, and gracefully handle responses from
older recordings that have no identity artifact.

## 7. Dependencies, deployment and resource estimate

### Observed Windows environment

- Python 3.11.9; PyTorch 2.8.0+cu128; CUDA available on the inspected machine.
- NVIDIA GeForce GTX 1650 with 4 GiB VRAM was detected in the prior environment
  audit. Deployment must still work without CUDA.
- 16 logical processors; 7.7 GiB visible RAM, with about 1 GiB free at the
  time checked.
- FFmpeg/FFprobe 9.0.2 can probe the H.264/AAC recordings. Neither executable
  is on the shell PATH, but project discovery finds the Windows installation.
- At the original read-only audit, OpenCV, Tesseract, and `pytesseract` were
  absent. The later implementation added OpenCV/`pytesseract`, and Tesseract
  5.4.0.20240606 with `eng`/`osd` was subsequently installed. Current details
  are in the hardware report.
- MediaPipe, Ultralytics/YOLO, EasyOCR, and PaddleOCR remain uninstalled.

### Proposed optional dependencies

- **Tesseract 5 + English trained data:** local CPU OCR; requires the Windows
  executable and trained-data file. A Python wrapper such as `pytesseract` is
  optional if the application invokes the executable directly.
- **OpenCV headless:** optional lightweight frame/tile geometry and temporal
  image analysis. Pillow is already present transitively; FFmpeg remains the
  decoder.
- **No YOLO, ByteTrack, face-recognition package, hosted API, or large neural
  model in the first pass.**
- **MediaPipe Face Landmarker or a dedicated active-speaker model:** not
  selected. Reconsider only after a representative clip proves that live
  mouth motion is present and a labelled evaluation set is approved.

No package was installed and no model was downloaded during the original
read-only investigation. The later small YuNet model and optional Python
dependencies are documented in the implementation reports. The current
Pyannote import warns that TorchCodec cannot load its built-in
decoder; its diagnostic lists FFmpeg 4–7, whereas this machine has FFmpeg 9.
The active pipeline supplies an in-memory waveform to the WhisperX diarization
wrapper, so the warning's effect on that exact path remains untested. Video
frame extraction can use FFmpeg directly.

### Resource guidance

The proposed OCR/layout-only stage is CPU-capable and does not require the
GTX 1650. Tesseract plus OpenCV/Pillow should have substantially lower memory
needs than face/person neural inference; estimate **a few hundred MiB to about
1 GiB** additional peak memory, subject to measurement. Frame decoding should
be sequential, at low sampling rates, and avoid retaining full video frames.
OCR cost grows with sampled frame count; sample layout changes and relevant
speaker-turn windows rather than OCR every source frame.

Eight GiB system RAM is a practical minimum for the OCR-only addition, with
16 GiB preferable when running the existing ASR/diarization and backend
together. These are planning estimates, not benchmarks. The inspected machine
had only about 1 GiB free, so it currently has little headroom for a full
ingestion plus video analysis. The initial implementation should be CPU-first,
bounded-memory, and benchmarked on an approved sample before processing a
meeting collection.

## 8. Limitations and unresolved questions

1. A visible Zoho display label is not necessarily a person's verified legal
   name; authoritative participant metadata or human review is needed.
2. The local inventory/API schema has not been captured, so attendee fields
   and any Zoho speaker-to-participant endpoint remain unknown.
3. Static portraits/avatars, camera-off participants, or frozen feeds cannot
   support mouth-motion matching. The sampled video includes such layouts.
4. No active-speaker UI marker was established. It must not be inferred from
   tile size, position, border color, or a single frame.
5. Multiple simultaneous speakers, screen sharing, tile reordering, clipped
   labels, low-resolution OCR, and stream offsets can all make matching
   ambiguous.
6. Pyannote can split one person into multiple clusters or merge speakers;
   cluster IDs are scoped to a recording and are not persistent participant
   IDs.
7. No identity algorithm has been tested against ground-truth speaker/name
   labels. No claim of working speaker identification is made.

## 9. Exact proposed files for a later approved implementation

**No implementation files are being changed now.** Following approval, the
proposed first-pass code scope is:

### New package

- `speaker_identification/__init__.py`
- `speaker_identification/schemas.py`
- `speaker_identification/participant_detector.py` — locate meeting UI tile
  regions; not YOLO person detection.
- `speaker_identification/participant_tracker.py` — associate tile
  observations using label and layout/time, not face identity.
- `speaker_identification/participant_ocr.py` — local Tesseract integration.
- `speaker_identification/active_speaker_detector.py` — only validated
  explicit UI activity evidence; return unavailable where no reliable signal
  exists. A lip-motion model is deferred.
- `speaker_identification/audio_video_matcher.py`
- `speaker_identification/identity_resolver.py`

### Existing files

- `auto_main.py` — invoke optional identity processing before the existing
  temporary-video cleanup.
- `app.py` — load optional identity artifacts and add backward-compatible
  evidence fields.
- `frontend/src/App.jsx` and `frontend/src/App.css` — render verified names,
  fallback IDs, and timestamps.
- `requirements.txt` — only if the approved implementation uses OpenCV or a
  Tesseract wrapper; Tesseract itself is a separate Windows executable.
- `tests/test_speaker_identity.py` — new focused tests for state gates,
  evidence, unknown/unverified behavior, and preservation of the canonical
  transcript.
- `tests/test_chat_api_compatibility.py` — extend response compatibility
  coverage.
- `README.md` and `PROJECT_GUIDE.md` — setup and artifact documentation.

Per-recording runtime outputs would be created under
`data/recordings/<recording_id>/speaker_identification/` as described above.
Do not modify `whisperx_full_diarization/run_pipeline.py` or
`scripts/download_zoho_recording.py` unless a verified source format requires
it. Do not overwrite or migrate the original diarized transcript.

## 10. Approval gates and implementation sequence

1. **Approve this design and its conservative verification policy.**
2. Provide a sanitized Zoho inventory/participant schema or confirm that
   participant metadata may not be queried. No API request should be made
   without approval.
3. Select an approved representative video and ground-truth speaker/name
   labels for evaluation. The current sample inspection is not a labeled
   validation set.
4. Confirm Tesseract/OpenCV installation and resource limits before adding
   dependencies. No large model is proposed for the first pass.
5. Before code edits, create a backup of all files in the approved change
   scope. This workspace has no Git checkpoint available.
6. Implement artifact generation first, then backend/frontend integration,
   with tests proving that canonical transcript bytes and existing RAG/API
   contracts remain unchanged.
7. Only report `VERIFIED` after evaluation on real, approved meeting videos;
   otherwise retain `UNVERIFIED` or `UNKNOWN`.

## 11. Implemented report addendum

### 11.1 Implemented scope

The implementation is conservative and additive. It does not modify the
canonical diarized transcript. Its runtime outputs are:

- `speaker_map.json`: one resolution status and optional name per Pyannote
  speaker ID.
- `identity_evidence.json`: timestamps, frame observations, OCR text,
  synchronization, active tile evidence, motion evidence, device policy,
  sampling coverage, and processing errors.
- `identified_transcript.json`: a copy of the canonical transcript with
  additive turn identity fields.
- `speaker_turns.json`: clean, embedding-ready turns while retaining source
  turn IDs and identity scopes.

The first implementation intentionally preserves `SPEAKER_XX` IDs. These IDs
are recording-specific Pyannote clusters and are not real-world identities.

### 11.2 Audio pipeline

The previously used voice pipeline is:

1. FFmpeg extracts mono 16 kHz WAV audio from the original MP4.
2. WhisperX performs transcription and word alignment.
3. The configured Pyannote community diarization pipeline creates
   `SPEAKER_XX` clusters.
4. Aligned words are assigned to the diarized segment with the greatest time
   overlap.
5. Adjacent words are merged into timestamped turn objects.
6. The canonical transcript remains the source of truth.

The available implementation uses:

- WhisperX/base for transcription and alignment.
- Pyannote `speaker-diarization-community-1` for diarization.
- CUDA when available, with a CPU fallback for transcription/diarization.
- A cleaned, incremental speaker-turn view for retrieval and embeddings.

This stage determines *who spoke in the timeline as a cluster*, not the legal
or display name of that person.

### 11.3 Visual and name-matching pipeline

The implemented visual stage has separate roles:

1. **PyAV/FFprobe** reads video presentation timestamps and measures the
   audio/video offset.
2. **OpenCV YuNet** locates faces and five landmarks. It does not perform face
   recognition, face embedding, or identity classification.
3. **OpenCV mouth-region optical flow** calculates candidate motion near the
   located mouth. It is not identity proof.
4. **Tesseract** OCRs candidate participant name regions.
5. **Layout and UI detection** locate participant tiles and active Zoom green
   borders or comparable UI activity.
6. **Name reconciliation** merges truncated or OCR-variant names only when they
   refer to the same stable tile and the variants are conservative subsets or
   highly similar.
7. **Identity resolver** applies fail-closed status rules.

A name is published as `VERIFIED` only when the repeated UI evidence policy is
supported and evidence occurs in at least two distinct, non-overlapping
diarized turns. A one-frame candidate or one-turn match remains
`UNVERIFIED`. Conflicting, absent, or unsupported evidence remains `UNKNOWN`.

### 11.4 Zoom and Zoho limitations

Zoom recordings can expose a clear active-speaker border and displayed name
tile. In the final optimized run on the supplied webcam meeting video,
7,527 frames were decoded in 62.6 minutes with no processing errors. The
speaker map improved to 4 `VERIFIED`, 0 `UNVERIFIED`, and 11 `UNKNOWN`
speakers.

The Zoho constraint is different:

- Multiple microphones may remain unmuted.
- Zoho may not expose a distinct active-speaker border comparable to Zoom.
- Open microphone state does not prove speaking.
- Camera, screen-share, static portrait, and avatar layouts may provide no
  moving mouth evidence.
- Displayed OCR names may be truncated or misread.
- Zoho API metadata inspected locally did not provide a verified mapping from
  API participant ID to Pyannote speaker cluster.
- The identity pipeline therefore cannot infer a name from audio voice alone
  or from a single visual hypothesis.

Mouth motion is useful only as a candidate signal during a speaking window.
It can help the investigation of a live-camera video, especially for an
external meeting demo, but it cannot establish identity by itself and should
not be used to publish a name.

### 11.5 Ollama and identity-label modifications

The chat model is a local Ollama Qwen 2.5 3B model. The LLM does not calculate
speaker identity. Identity values are resolved before the context reaches
Ollama.

Changes made to user-facing behavior:

- Verified names replace `SPEAKER_XX` only for verified turns.
- `UNVERIFIED` candidate names are not sent to Ollama as facts.
- `UNKNOWN` speakers retain the original `SPEAKER_XX` label.
- Citations retain `TURN_XXXX` and speaker evidence.
- Canonical speaker IDs remain in internal data for traceability.
- The Ollama prompt requires every factual sentence to have a turn citation.
- The prompt explicitly prohibits invented participant names.
- Identity mappings are meeting-local and are not transferred across meetings.

This change prevents an internal cluster ID or turn label from being presented
as a person name, but it does not create identities without evidence.

### 11.6 File-purpose summary

| File | Purpose |
|---|---|
| `main.py` | Processes configured pending recordings. |
| `auto_main.py` | Orchestrates download, FFmpeg, transcription, passages, embeddings, cleanup, and identity sidecar integration. |
| `whisperx_full_diarization/run_pipeline.py` | Runs WhisperX alignment and Pyannote diarization. |
| `speaker_identification/pipeline.py` | Main visual identity pipeline and evidence aggregation. |
| `speaker_identification/video_sync.py` | FFprobe/PyAV timing, stream offsets, and lazy frame decoding. |
| `speaker_identification/participant_detector.py` | YuNet face and landmark localization only. |
| `speaker_identification/participant_tracker.py` | Short-gap spatial tracking of detected face boxes. |
| `speaker_identification/mouth_motion_analyzer.py` | Candidate optical-flow mouth-region evidence. |
| `speaker_identification/participant_ocr.py` | Tesseract full-frame and name-strip OCR. |
| `speaker_identification/layout_classifier.py` | Recognizes participant tiles, sidebars, browser chrome, and shared-screen regions. |
| `speaker_identification/participant_ui_detector.py` | Detects Zoom borders and Zoho/UI activity evidence. |
| `speaker_identification/speaker_ui_matcher.py` | Matches active UI/turn evidence and reconciles OCR name variants. |
| `speaker_identification/identity_resolver.py` | Applies trusted mappings, manual confirmations, and fail-closed status rules. |
| `speaker_identification/schemas.py` | Builds additive identified transcripts and clean speaker-turn sidecars. |
| `speaker_identification/manual_identity_store.py` | Validates and stores reviewed participant mappings. |
| `speaker_identification/device_manager.py` | Reports PyTorch/CUDA availability and component device policy. |
| `app.py` | FastAPI retrieval, Ollama generation, citations, and identity display gating. |
| `similarity_search.py` | Standalone local semantic search/QA utility. |
| `frontend/src/App.jsx` | Meeting selection, chat, summary, decisions, action items, and source rendering. |
| `frontend/src/speakerLabel.test.js` | Confirms that only verified identities display real names. |
| `videoExtraction/videoextraction.py` | Standalone local MP4 speaker-timeline and evidence extractor. |

### 11.7 Operational conclusion

The project is technically able to discover and verify some real names in
meeting recordings that expose stable participant labels and an active-speaker
indicator. It is not currently able to guarantee 15-of-15 or 100% name
identification for arbitrary meetings.

Reliable use requires at least one independent identity source:

- a trusted participant roster or meeting API field,
- a validated active-speaker UI indicator,
- clear OCR and repeated evidence in distinct turns,
- or explicit reviewed/manual confirmation.

The resulting system should therefore present real names only as verified
facts, keep diarization IDs visible for unresolved speakers, and surface
candidates only as unverified hypotheses outside answer generation.
