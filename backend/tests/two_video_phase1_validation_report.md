# Two-Video Phase 1 Validation Report

## Status

**Phase 1 implementation and real-video processing completed.**

Both recordings were downloaded by the existing Zoho/Brain integration and
processed independently with FFmpeg, WhisperX, Pyannote, word alignment, the
existing searchable-passage builder, and the existing all-MiniLM-L6-v2
embedding pipeline. Identity sidecars were generated conservatively. No
identity was promoted to `VERIFIED`.

This is a conversation-structure and pipeline validation, not a speaker-name
accuracy validation. No manually labeled ground truth was supplied.

## Video 1

- Recording ID: `901472b61fac3316cf425ff27dd17c72c48737d90cb75603d57ee14a5a34e9ff`
- MP4:
  `D:\BlockTxm_MultiMeeting\data\recordings\901472b61fac3316cf425ff27dd17c72c48737d90cb75603d57ee14a5a34e9ff\original.mp4`
- MP4 size: 279,088,640 bytes
- Audio: AAC, 2540.288 seconds, stream start 0
- Video: H.264, 1920x1080, 15 FPS, 2540.268 seconds, stream start 0
- Diarized turns: 249
- Aligned words: 4,456
- Declared speaker IDs: 12 including `SPEAKER_UNKNOWN`
- Conversation order: chronological
- Timestamp/word validation: finite and valid
- Pyannote segments: 561
- Passages: 63
- Embeddings: 384 dimensions, normalized, cosine metadata
- Identity: 0 VERIFIED, 0 UNVERIFIED, 12 UNKNOWN
- Identity pipeline: 287 frames, 215.773 seconds
- Device: WhisperX/Pyannote CUDA; embeddings CUDA; PyAV/OpenCV/Tesseract CPU

Canonical transcript:
`D:\BlockTxm_MultiMeeting\data\recordings\901472b61fac3316cf425ff27dd17c72c48737d90cb75603d57ee14a5a34e9ff\transcripts\diarized_transcript.json`

Identity sidecars:
- `speaker_identification/speaker_map.json`
- `speaker_identification/identity_evidence.json`
- `speaker_identification/identified_transcript.json`

The map contains no participant names and marks every speaker UNKNOWN. OCR
strings in the evidence are not promoted to identities.

## Video 2

- Recording ID: `20b97702d0dbc34859c2b88687a991ba31dfb757c1f5cc4fea1ef610a9d57fd0`
- MP4:
  `D:\BlockTxm_MultiMeeting\data\recordings\20b97702d0dbc34859c2b88687a991ba31dfb757c1f5cc4fea1ef610a9d57fd0\original.mp4`
- MP4 size: 238,355,230 bytes
- Audio: AAC, 2169.557 seconds, stream start 0
- Video: H.264, 1920x1080, 15 FPS, 2169.536 seconds, stream start 0
- Diarized turns: 211
- Aligned words: 3,983
- Declared speaker IDs: 12 including `SPEAKER_UNKNOWN`
- Conversation order: chronological
- Timestamp/word validation: finite and valid
- Pyannote segments: 498
- Passages: 54
- Embeddings: 384 dimensions, normalized, cosine metadata
- Identity: 0 VERIFIED, 2 UNVERIFIED, 10 UNKNOWN
- Identity pipeline: 264 frames, 223.890 seconds
- Device: WhisperX/Pyannote CUDA; embeddings CUDA; PyAV/OpenCV/Tesseract CPU

Canonical transcript:
`D:\BlockTxm_MultiMeeting\data\recordings\20b97702d0dbc34859c2b88687a991ba31dfb757c1f5cc4fea1ef610a9d57fd0\transcripts\diarized_transcript.json`

Identity sidecars:
- `speaker_identification/speaker_map.json`
- `speaker_identification/identity_evidence.json`
- `speaker_identification/identified_transcript.json`

The two UNVERIFIED entries are candidate labels, not verified participant
names. They must not be presented as speaker facts in chat responses.

## Transcript Integrity

For both recordings:

- All turns are present in chronological order.
- Turn IDs, start/end values, speaker IDs, text, overlap fields, words, and
  canonical schema fields were preserved in the identity sidecar.
- The identity pipeline generated separate sidecars and did not replace the
  canonical transcript.
- No canonical transcript was overwritten during validation.
- MP4 files and extracted WAV files remain in their recording directories.

## Embedding and Search Validation

The existing embedding implementation generated 63 passages for Video 1 and
54 passages for Video 2. Both metadata files record:

- `sentence-transformers/all-MiniLM-L6-v2`
- 384 dimensions
- normalized vectors
- cosine similarity
- recording ID
- source passage file
- passage IDs and turn/timestamp metadata

No separate vector database was introduced.

## Identity Limitations

- The original Zoho transcript text does not supply a trusted
  speaker-ID-to-person mapping.
- OCR names are weak visual labels and remain UNVERIFIED or UNKNOWN.
- Face detection localizes faces and mouth regions but does not identify
  people.
- No face recognition or facial embeddings were used.
- Mouth motion was not treated as proof of identity.
- TalkNet/SyncNet were not added or downloaded.
- No manual ground-truth labels exist, so real-name accuracy is not claimed.

## Known Processing Observations

- The installed TorchCodec was incompatible with FFmpeg 9.0.2/PyTorch 2.8.
  WhisperX/Pyannote continued successfully with their existing CUDA pipeline.
- Two GPU-heavy jobs were initially started concurrently but one was stopped;
  subsequent speech runs and identity work were executed sequentially.
- The identity pipeline reports PyAV, OpenCV, and Tesseract CPU usage.

## Automated Checks

- 54 unit tests passed.
- Python compilation passed.
- `pip check` found no broken requirements.
- FastAPI import/OpenAPI route checks passed for the local-recording and chat
  application.
- Frontend lint passed with two existing initialization warnings.
- Frontend Vite production build passed.
- Similarity-search smoke tests returned real passages and timestamps for both
  recording indexes.

## Remaining Phase 2 Work

The frontend local-upload API and controls exist, but this run does not
launch or browser-test the complete frontend workflow. An actual uploaded
local file must be submitted through the running frontend and backend before
claiming end-to-end upload, indexing, and chat success.
