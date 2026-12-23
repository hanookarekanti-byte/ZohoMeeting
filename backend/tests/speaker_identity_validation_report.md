# Speaker Identity Validation Report

## Current implementation after the 2026-11-19 policy correction

The identity matcher uses only synchronized Zoho active-speaker indicators
adjacent to OCR name candidates. Microphone and camera observations are
diagnostic only: open-mic state is not speaking evidence, and camera-icon
position/state is never used to infer microphone state. OCR is not identity
proof. A global UI-derived mapping requires matching evidence in at least two
distinct, non-overlapping diarized turns; repeated frames within one turn
count as one speaking event. No accuracy percentage is claimed because no
manually labelled evaluation set exists.

The API, summaries, citations, frontend source cards, and future embedding
builds display a real name only when the mapping passes the verified-evidence
gate. Otherwise they retain the canonical speaker ID. Legacy UI-based
`VERIFIED` mappings without two distinct verified turn IDs are ignored at read
time; stored transcripts, passage metadata, and embeddings are not rewritten.
RAG retrieval remains based on the existing passages and canonical turns even
when all participant names are unresolved.

Automated results for this correction are recorded in the post-correction
validation section above. The corrected code has **not** been rerun on a real MP4.
Historical real-recording observations and prior vector artifacts below
describe runs made before this policy correction and are not post-change
identity validation.

## Post-correction automated validation

- Focused identity, API compatibility, and dependent citation tests: **64
  passed**.
- Full Python test suite: **86 passed**.
- `py_compile` for every modified Python file: **passed**.
- Frontend speaker-label tests: **2 passed**.
- Vite production build: **passed**.
- Frontend lint: **completed with two React immutability warnings** at
  `frontend/src/App.jsx` lines 85–86 (`checkBackend` and `loadMeetings`);
  no lint errors were reported.
- Real MP4 validation after this correction: **not tested**. Automated tests
  use synthetic fixtures and do not establish real-recording identity
  accuracy.

YuNet performs face localization only; no face recognition, face embeddings,
or voiceprints are used. Mouth-motion evidence remains candidate-only.
TalkNet, SyncNet, YOLO, and ByteTrack were not installed or downloaded.

## Historical results (pre-correction; not current policy validation)

Both recordings now also have a separate `speaker_identification/speaker_turns.json`
for embedding input. It joins only adjacent same-speaker, non-overlapping
turns with a gap of at most 1.2 seconds and retains source turn IDs, word
timings, chunks, and full text. The existing 249- and 211-turn transcripts
already met this grouping rule, so no additional turns were merged. Validation
confirmed that every canonical source turn appears exactly once in the
derived JSON; only the 28 verified second-recording turns carry a real name.

### Live Zoho ingestion-to-embedding smoke test

Recording
`36dc1b9dbe2d03e0712bc6f5f02d8b3413acb2fcc25ffbb76ad60a0923576a79` was
selected from the Zoho inventory after its original transcript download
contained 2,416 words. Its 165,228,442-byte MP4 downloaded successfully
(one transient HTTP 504 was retried), and FFmpeg extracted a 48,116,472-byte
WAV. WhisperX/Pyannote produced 164 turns, 2,334 aligned words, and five
speaker clusters. The clean turn JSON retained all 164 source turns exactly
once. Searchable-passage generation and embedding succeeded with 35 passages
and a finite, normalized `35 x 384` matrix.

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
every turn. The canonical transcript hash remains
`1cb5566bf4086dc06daddba1ef037487e69ee3863f18dd0815ed413901ab1196`, and the
source MP4 and WAV remain present. Embeddings were not rebuilt; the existing 35
searchable passages and finite `35 x 384` embedding matrix remain unchanged.
`app.discover_recordings()` still marks the meeting **Ready to chat**. No server was started.

Mic-only matching also requires that every other detected participant tile
have a known microphone state. A frame-level recheck at 267 seconds found
Benjamin Piscoya with an open-mic candidate while Rohan and Jo had unknown mic
states; this is not exclusive evidence and must not map that voice to Benjamin.
The frame remains unverified pending stronger active-speaker evidence.
Even when other tiles' states are known, an exclusive open mic is candidate
evidence only: it does not prove that the participant is speaking and cannot
by itself verify a speaker-to-voice mapping.

An optional per-recording `identity_confirmations.json` now supports
human-reviewed mappings from a stable Pyannote speaker ID to a participant
name. It requires evidence turn IDs that exist in the canonical transcript,
belong to that speaker, and are not marked as overlapping. A confirmed mapping
is retained across all turns for that speaker ID, even when automatic
turn-local candidates conflict. No confirmation file was added; the verified
mapping in the selected second recording came from repeated Zoho active-speaker
indicators, not manual input. The first recording was also rerun; it had no
active-indicator observations and no verified speaker mappings.

### Results on actual paired recordings

| Recording ID | Turns / aligned words | Identity map | Frames / elapsed | Errors |
|---|---:|---|---:|---:|
| `901472b61fac3316cf425ff27dd17c72c48737d90cb75603d57ee14a5a34e9ff` | 249 / 4,456 | 0 VERIFIED, 5 UNVERIFIED, 7 UNKNOWN | 209 / 263.257 s | 0 |
| `20b97702d0dbc34859c2b88687a991ba31dfb757c1f5cc4fea1ef610a9d57fd0` | 211 / 3,983 | 1 VERIFIED, 3 UNVERIFIED, 8 UNKNOWN | 189 / 319.929 s | 0 |

Both have reliable container stream timing with 0-second start offset. The
audio/video duration differences were about -20 ms. Unverified candidate
names remain OCR/UI hypotheses only:

- Global map, recording `901472...`: `SPEAKER_00` → Serena Mirazon;
  `SPEAKER_01` → Jo; `SPEAKER_06` → Victor Rezende Dutra;
  `SPEAKER_09` → Benjamin Piscoya.
- Global map, recording `20b977...`: `SPEAKER_04` → Benjamin Piscoya
  (`VERIFIED`); `SPEAKER_02` and `SPEAKER_07` → Jo (`UNVERIFIED`);
  `SPEAKER_UNKNOWN` → `srilakshmi Kulk.` (`UNVERIFIED`).

Individual turns may also carry additional one-off `candidate_name` values
inside `speaker_identity`. For example, `SPEAKER_08` overlaps several
different participant-name candidates in the second recording and therefore
remains `UNKNOWN` globally. Such turn-local candidates are not promoted to
the global speaker map.

`SPEAKER_UNKNOWN` also had candidate OCR labels in both recordings, but it
cannot establish a stable diarized voice identity. These candidates are not
speaker facts and are not injected into chat answers.

### Active-indicator evidence and limits

The second recording contains several Zoho screen layouts. At 673.867 s, the
green audio bars appeared beside Jo while `SPEAKER_07` was diarized. At
677.933 s and 682.469 s, the same bars appeared beside Benjamin Piscoya while
`SPEAKER_04` spoke in the non-overlapping `TURN_0064`. That repeated,
timestamped match verified `SPEAKER_04`; the name was propagated to its 28
turns. The detector also found one Jo marker for `SPEAKER_07`, but one sample
was insufficient for a global speaker-ID mapping. A Palak Singhal marker
conflicted with other candidates for `SPEAKER_01`, so that speaker remains
`UNKNOWN`. Other absent or conflicting indicators were not guessed.

The first recording was processed with the same detector: it produced zero
active-indicator observations and retained 0 VERIFIED, 5 UNVERIFIED, and
7 UNKNOWN speakers. No human-labeled ground truth was supplied, so the
automatic result is grounded in explicit Zoho speaking indicators when
present and synchronized Pyannote timestamps, not an external accuracy
benchmark.

The candidate logic retains the original Pyannote speaker IDs and timestamps.
`identified_transcript.json` is an additive copy with `speaker_name`,
`identity_status`, and `speaker_identity` per turn plus a speaker summary.
Structural comparison confirmed all canonical root and turn fields, words,
timestamps, and speaker IDs are preserved. The canonical SHA-256 values were:

- `901472...`: `3999ecfa251f594809c6d83fd33aa96347e658db02d432e6a249092e8fb8374e`
- `20b977...`: `009de680d4f84c4acedcf187dc6a49bc46975bb30d86242f75af3f9a3723a89e`

The first MP4 is 279,088,640 bytes with SHA-256
`a78d49fcfc443111d41c10426b04e05c329356a800ed599a6af36e3cdec274ff`;
the second is 238,355,230 bytes with SHA-256
`7d9e0cc745e543d4330e18bf04a52b0e7d472984155d5b0731aa141a50930432`.
Both originals remain present. Sidecars are in each recording's
`speaker_identification` directory.

The identity stage used OpenCV/Tesseract/PyAV on CPU. `torch_device=cuda:0`
records a successful device availability probe only; no identity model ran on
CUDA. Peak process working sets were 1,546,317,824 bytes and 1,387,233,280
bytes. Processing took 263.257 s and 319.929 s. The full hardware details are
in [`docs/HARDWARE_AND_GPU_REPORT.md`](../docs/HARDWARE_AND_GPU_REPORT.md).

### Regression checks

- `python -m unittest discover -s tests -q`: 75 tests passed after adding
  confirmation validation, speaker-labelled embedding, name-only user-facing
  citations, substantive-output prompt coverage, active-speaker indicator
  handling, camera-off regression coverage, clean speaker-turn output, and
  embedding fallback when identity detection is unavailable.
- `python -m compileall -q speaker_identification app.py auto_main.py tests`:
  passed.
- `pip check`: no broken requirements.
- FastAPI imported successfully and exposed 11 routes; the backend was not
  started.
- Frontend lint exited successfully with two existing `react(immutability)`
  warnings in `App.jsx`; the Vite production build succeeded. Neither server
  was started.

The paired-recording validation used two existing real recordings; the live
smoke test above added one newly downloaded Zoho recording. No synthetic
transcripts or recordings were used. No accuracy claim is made because
manually labeled speaker/name ground truth is unavailable. A verified name
requires a trusted Zoho speaker mapping, explicit human confirmation, or a
separately validated active-speaker indicator. The FastAPI chat loader and
frontend source cards continue to consume only `VERIFIED` mappings; candidate
labels are not displayed as facts.

## Historical result (superseded by the current rerun above)

The exact Phase 1 MP4 completed the existing FFmpeg/WhisperX/Pyannote pipeline
and the separate audiovisual identity pipeline. The sidecars preserve the
249 diarized turns, word arrays, timestamps, original speaker IDs, and all
other original turn fields. Source MP4 and transcript hashes were unchanged.

**Real-name identification is not validated.** No speaker is `VERIFIED`.
One speaker has an unverified OCR/visual candidate; the remaining speakers are
`UNKNOWN`. The inspected video intervals show a screen-share recording with
small participant tiles, mostly static portraits/avatar images, and no
confirmed active-speaker indicator. This run proves that the pipeline
processes real non-empty diarized turns and records evidence; it does not prove
that any candidate is the person who spoke.

The requested `tests/real_recording_extraction_report.md` was not present.
The original recording folder had no canonical diarized transcript or WAV.
The existing audio extraction and WhisperX/Pyannote pipeline was authorized
and run into an isolated temporary directory; the plain-text
`original_transcript.txt` and source MP4 were not overwritten.

## Real-recording run

| Measure | Result |
|---|---|
| Recording ID | `901472b61fac3316cf425ff27dd17c72c48737d90cb75603d57ee14a5a34e9ff` |
| Source video | `data/recordings/01_Meeting_1068403505_2026-11-06_17-57-52/original.mp4` |
| Source video SHA-256 | `A78D49FCFC443111D41C10426B04E05C329356A800ED599A6F36E3CDEC274FF` |
| Extracted WAV | Temporary validation directory; 81,289,294 bytes |
| WAV SHA-256 | `F495B2FE455878DE1BC33583114525729A49EA96EE6DACA2A6B6B57688C5485C` |
| WhisperX/Pyannote result | 249 turns, 4,456 aligned words, 561 diarization segments, 2,540.288 s |
| Identity input transcript SHA-256 | `3999ECFA251F594809C6D83FD33AA96347E658DB02D432E6A249092E8FB8374E` |
| Transcript speaker IDs | 11 declared IDs; `SPEAKER_UNKNOWN` also occurs in turns |
| Audio/video timing | Both streams start at 0.000 s; audio is 2,540.288 s, video 2,540.268 s; 20 ms duration difference |
| Identity samples | 106 frames decoded; 266 face observations; 211 optical-flow/motion observations |
| OCR | 3,220 observations and 833 distinct strings; participant-label candidates were read, mixed with substantial unrelated UI text and OCR noise |
| Turn-to-video evidence | 21 of 249 turn-evidence rows had a visual candidate; 228 were unavailable for lack of repeated mouth-motion evidence |
| Resolver result | 0 `VERIFIED`, 1 `UNVERIFIED`, 11 `UNKNOWN` |
| Candidate | `SPEAKER_02` -> `Benjamin Piscoya`, `UNVERIFIED` only |
| Processing | 154.202 s; peak process working set 1,227,259,904 bytes; no pipeline errors |
| Inference devices | PyAV/OpenCV/Tesseract CPU; no TalkNet/SyncNet or other active-speaker model was run. PyTorch reported CUDA available, but only its small device probe ran (8,765,440 bytes allocated). |

OCR returned repeated displayed-label candidates including `Rohan Thite`,
`Hanook Arekanti`, `Preetha Sivanandam`, `Benjamin Piscoya`,
`Malavika Reddy Goka`, and `Emmanual Valenciano`. These are OCR strings from
the video, not confirmed participant metadata or speaker mappings; some tile
labels are truncated in the frames. Of the 833 distinct OCR strings, many
were application UI text, partial names, or misreads. The one speaker-map
candidate remains `UNVERIFIED`; there is no trusted Zoho
speaker-to-participant mapping or manually confirmed label set.

### Manual interval inspection

Representative frames were inspected for:

- `TURN_0211` / `SPEAKER_02`, at 2144.5–2147.5 s and 2161.019 s;
- `TURN_0212` / `SPEAKER_02`, at 2204.392 s; and
- an `UNKNOWN` turn for comparison.

The reviewed intervals show a shared desktop/application occupying most of
the video and a narrow participant gallery. Participant labels are visible,
but the reviewed tiles show camera-off indicators and static portraits or
avatar placeholders, including across consecutive frames. No repeatable
active-speaker border or other speaking indicator was confirmed.
Screen-content motion is not proof of mouth motion, so these intervals cannot
validate the `SPEAKER_02` candidate.

The three sidecars were written to
`data/recordings/01_Meeting_1068403505_2026-11-06_17-57-52/speaker_identification/`:

- `speaker_map.json` — SHA-256 `C73FBFD275D0E08873B40408F3062DE0C71384540DAA926CF0D5FD20D11BC167`
- `identity_evidence.json` — SHA-256 `19E1461C2E87D75CEE9F7A73599E2AA66BDF8265E6471B34F298DA82F2B7DFCF`
- `identified_transcript.json` — SHA-256 `6086C6A2F87BFD6DBD62BD06F958BC1382B059F8F2C51C831277328B29E3F7A4`

The derived transcript has 249 turns. A structural comparison confirmed that
all original root fields, turn fields, word arrays, timestamps, and speaker
IDs are preserved; only `speaker_identity` was added. The original plain-text
transcript remains unchanged. No canonical `transcripts/diarized_transcript.json`
was present or created.

## Active-speaker model evaluation

- **TalkNet:** its upstream README describes an audio-visual active-speaker
  model and pretrained AVA/TalkSet checkpoints. The README also warns that
  AVA-trained behavior may transfer poorly to out-of-domain video. The
  published setup uses an older/unpinned Python/PyTorch dependency set; its
  CPU instructions require source edits. A root `LICENSE` file was not found
  at the inspected upstream path. It was not installed or downloaded.
- **SyncNet:** its upstream README describes audio/video synchronization and
  selecting a speaker among multiple faces. The repository provides a CPU
  environment, but it specifies Python 3.10 and PyTorch 2.5.1, unlike this
  project's Python 3.11/PyTorch 2.8 environment. A root `LICENSE` file was not
  found at the inspected upstream path. It was not installed or downloaded.
- **Decision:** neither model is justified for this recording yet. The video
  is primarily a screen share with small participant tiles. The reviewed
  tiles showed camera-off indicators and static images; models operating on
  moving face crops cannot make static portrait tiles speak. First establish
  a usable live-camera interval and evaluate a
  separately isolated, version-pinned model environment against manual
  ground truth. Do not use face recognition. YOLO/ByteTrack would add
  detection/tracking but cannot provide participant identity or active-speaker
  evidence by themselves.
- **Minimum reliable route for this recording:** a trusted Zoho
  speaker-to-participant mapping, if one is available, or explicit human
  confirmation. A participant roster or OCR label alone is insufficient.

## Local-video ingestion integration

The frontend now offers browser MP4 upload and a second action for the
backend-configured `ZOHOMEETINGIQ_LOCAL_VIDEO_PATH`. Valid local videos get a
separate content-hash recording ID and enter the existing
`auto_main.process_recording` path, which creates the diarized transcript,
searchable passages, embeddings, and optional identity sidecars. The uploaded
MP4 is retained. The API validates MP4 format, audio/video streams, and a 1 GiB
size limit before queueing an in-memory background job.

If local media validation fails, fallback is restricted to the explicitly
selected non-local Zoho recording ID. No other/next Zoho recording is chosen.
Transcription or embedding failures do not trigger fallback. Job status is
available from `GET /api/local-recordings/jobs/{job_id}`; an in-progress job
does not survive a backend restart.

The supplied real MP4 passed the new media validator (279,088,640 bytes).
Focused unit tests cover multipart staging, MP4 stream validation, independent
local IDs, selected-recording fallback, and background job status. The upload
endpoint was not used to re-run the full 42-minute transcription; the original
WhisperX/Pyannote and identity stages were run separately as recorded above.
Using that real transcript, the existing passage builder produced 63 passages
and `all-MiniLM-L6-v2` generated finite, normalized `float32` vectors with
shape `63 x 384` on CUDA (peak PyTorch allocation 140,740,096 bytes). These
vectors were kept in the temporary validation directory; no production
embedding index was changed. The checksum-verified YuNet model used for the
identity run is now also available in the standard user model cache. No
backend/frontend server was started.

No additional real recordings were processed. The earlier workspace survey
found no additional valid MP4s paired with non-empty diarized transcripts;
the other available transcripts belonged to different recordings. No
synthetic empty-turn input was used for this real-recording run.

## Previous exploratory video-only run (not Phase 2 acceptance)

The table below records a sparse diagnostic sweep from the previous work
session. Eight videos used synthetic empty-turn JSON and the remaining video
had an empty canonical transcript. Those runs are retained for transparency,
but **do not satisfy** the current instruction to validate real speaker turns;
they are excluded from identity accuracy and acceptance claims.

## Procedure and data protection

- Ran the pipeline against all nine existing `original.mp4` files.
- Used only a co-located canonical transcript when present; eight videos had
  no matching transcript and were given synthetic empty-turn JSON in temporary
  directories during that earlier exploratory run.
- The one co-located canonical transcript had zero conversation turns.
- Existing non-empty diarized transcripts belong to other recording IDs and
  were not paired to these videos.
- Sampled three presentation timestamps per video at approximately 15%, 50%,
  and 85% of duration. These samples test media probing and sparse face
  localization only; they do not establish active-speaker or identity
  accuracy.
- All nine MP4 SHA-256 hashes were unchanged before and after the pipeline.
  The pipeline's canonical transcript hash check also passed.
- All generated artifacts were written inside a temporary directory, which
  was removed automatically. No canonical transcript, source video, WAV, or
  production identity artifact was overwritten.

## Per-video results

`Faces` lists detections in the three decoded samples, in timestamp order.
The offset is the measured audio/video stream offset; a reliable zero offset
does not provide an audio-speaker-to-person mapping.

| Recording | Transcript used | Duration (s) | A/V offset (s) | Faces | OCR / motion | Pipeline time (s) |
|---|---|---:|---:|---:|---:|---:|
| `01_Meeting_1068403505_2026-11-06_17-57-52` | Synthetic empty turns | 2540.268 | 0.000 | 4 / 3 / 2 | 0 / 0 | 6.755 |
| `02_Meeting_1033421862_2026-11-05_23-50-01` | Synthetic empty turns | 628.735 | 0.000 | 1 / 0 / 0 | 0 / 0 | 0.244 |
| `03_Meeting_1033421862_2026-11-05_23-05-37` | Synthetic empty turns | 2113.469 | 0.000 | 0 / 0 / 0 | 0 / 0 | 0.244 |
| `04_Meeting_1033421862_2026-11-04_22-55-45` | Synthetic empty turns | 2195.933 | 0.000 | 0 / 0 / 0 | 0 / 0 | 0.304 |
| `33b3ff497d92289ecb30eb30e5727c0e8c45ab8d71cd100e9e8250f5b29f8f59` | Synthetic empty turns | 1724.603 | 0.000 | 0 / 0 / 0 | 0 / 0 | 0.252 |
| `36dc1b9dbe2d03e0712bc6f5f02d8b344f4ed8c74b5e8f5f0cfd1405df4689ab` | Synthetic empty turns | 608.669 | 0.000 | 0 / 0 / 0 | 0 / 0 | 0.226 |
| `51b758026518eea5fb44275c662031c8c3e77d71ee618dcdaed0ec4592518ad4` | Synthetic empty turns | 628.735 | 0.000 | 1 / 0 / 0 | 0 / 0 | 0.238 |
| `e15747d513bce2290f97730a91cab847645857c940f6e6c8a3c836ff76fb854c` | Synthetic empty turns | 1318.268 | 0.000 | 0 / 0 / 0 | 0 / 0 | 0.332 |
| `fea1123b9e2d7bcb3e1efabcc62df2a4182cb8d86187f3ebdd6fc4626d346805` | Co-located canonical, zero turns | 655.067 | 0.000 | 1 / 0 / 0 | 0 / 0 | 0.281 |

All nine media probes reported reliable stream timing. The earlier identity
pipeline decoded 27 frames total and recorded 12 face observations. OCR
produced zero labels because Tesseract was not installed at that time. No
mouth-motion observations were available because there were no matched speaker
turns or closely spaced samples. No active-speaker model was installed.

The pipeline returned zero speaker-map entries in these runs because the
turns and speaker-ID lists were empty. This is **not** a measured UNKNOWN
identity rate, nor evidence of identity accuracy.

The later Tesseract installation was verified directly at
`C:\Program Files\Tesseract-OCR\tesseract.exe` (5.4.0.20240606); the available
languages are `eng` and `osd`. OCR was not rerun on frames because the required
matching non-empty diarization input is still absent.

## Automated checks

- `python -m unittest discover -s tests -q`: **54 tests passed** in 35.895 s
  on the final run.
- `python -m compileall -q speaker_identification app.py auto_main.py tests`:
  completed successfully.
- `python -m pip check`: no broken requirements.
- Frontend `npm.cmd run lint`: exit code 0; reported two `react(immutability)`
  warnings at the unchanged `checkBackend` and `loadMeetings` initialization
  sites. The same lines are present in the pre-change backup.
- Frontend Vite production build: succeeded (2,217 modules transformed).
- FastAPI import and OpenAPI route checks: succeeded, including the local-video
  submission and job-status routes.
- A 512x512 CUDA matrix smoke test returned finite values on the GTX 1650.
- TorchCodec native import failed against the installed FFmpeg 9.0.2; see
  [`docs/HARDWARE_AND_GPU_REPORT.md`](../docs/HARDWARE_AND_GPU_REPORT.md).

## Remaining validation required

1. Obtain a trusted first-party speaker-to-participant mapping or create a
   manually reviewed speaker/name ground-truth set with timestamps.
2. Test active-speaker matching only on intervals with visible live camera
   video; evaluate false matches and abstentions on screen-share, layout
   changes, overlap, and cameras-off cases.
3. If considering TalkNet or SyncNet, resolve upstream licensing, isolate and
   pin dependencies, then test on this actual layout before deployment.
4. Locate additional recordings with matching non-empty diarized transcripts
   before expanding the real-recording evaluation.
5. Keep all current candidates `UNVERIFIED`; do not claim real-name
   identification accuracy or expose candidate names as facts.
