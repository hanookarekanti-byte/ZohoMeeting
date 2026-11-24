import assert from "node:assert/strict";
import test from "node:test";

import {
  SpeakerReviewApiError,
  fetchSpeakerReview,
  getSpeakerReviewUrls,
  putSpeakerMapping,
  putTurnOverride,
} from "./speakerReviewApi.js";
import {
  buildSpeakerMappingPayload,
  buildTurnOverridePayload,
  countInheritedTurns,
  formatTimestamp,
  getSpeakerMappingCounts,
  getTurnClipBounds,
  mappingNeedsConfirmation,
  reachedClipEnd,
  resolveTurnIdentity,
  sortTurnsChronologically,
} from "./speakerReviewModel.js";

function response(data, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => data,
  };
}

function reviewResponses(meetingId, turns = []) {
  return {
    transcript: {
      meeting_id: meetingId,
      transcript_sha256: "a".repeat(64),
      turns,
    },
    identities: {
      meeting_id: meetingId,
      transcript_sha256: "a".repeat(64),
      current_transcript_sha256: "a".repeat(64),
      mapping_status: "CURRENT",
      mapping_version: 0,
      speaker_mappings: {},
      turn_overrides: {},
    },
    status: {
      meeting_id: meetingId,
      mapping_status: "CURRENT",
      mapping_version: 0,
      transcript_sha256: "a".repeat(64),
      current_transcript_sha256: "a".repeat(64),
    },
  };
}

test("loads turn, identity, and status data using the selected meeting ID", async () => {
  const requests = [];
  const values = reviewResponses("meeting-a", [
    { turn_id: "TURN_1", start: 5, end: 7, speaker_id: "SPEAKER_00", text: "Hi" },
  ]);
  const fetchImpl = async (url) => {
    requests.push(url);
    if (url.endsWith("/transcript-turns")) return response(values.transcript);
    if (url.endsWith("/speaker-identities/status")) return response(values.status);
    return response(values.identities);
  };

  const result = await fetchSpeakerReview("meeting-a", {
    apiBase: "http://local",
    fetchImpl,
  });

  assert.equal(result.transcript.turns[0].turn_id, "TURN_1");
  assert.equal(requests.length, 3);
  assert.ok(requests.every((url) => url.includes("/meetings/meeting-a/")));
});

test("does not accept identity data returned for another meeting", async () => {
  const values = reviewResponses("meeting-b");
  const fetchImpl = async (url) => {
    if (url.endsWith("/transcript-turns")) return response(values.transcript);
    if (url.endsWith("/speaker-identities/status")) return response(values.status);
    return response(values.identities);
  };

  await assert.rejects(
    fetchSpeakerReview("meeting-a", { apiBase: "http://local", fetchImpl }),
    (error) => error instanceof SpeakerReviewApiError && error.status === 409,
  );
});

test("displays unresolved turns as their speaker ID, never as a candidate name", () => {
  const result = resolveTurnIdentity(
    { turn_id: "TURN_1", speaker_id: "SPEAKER_01" },
    { mapping_status: "CURRENT", speaker_mappings: {}, turn_overrides: {} },
  );
  assert.equal(result.displayName, "SPEAKER_01");
  assert.equal(result.verificationStatus, "UNKNOWN");
  assert.equal(result.identityVerified, false);
});

test("displays a participant name only for a VERIFIED speaker mapping", () => {
  const result = resolveTurnIdentity(
    { turn_id: "TURN_1", speaker_id: "SPEAKER_01" },
    {
      mapping_status: "CURRENT",
      speaker_mappings: {
        SPEAKER_01: { status: "VERIFIED", participant_name: "Alex" },
      },
      turn_overrides: {},
    },
  );
  assert.equal(result.displayName, "Alex");
  assert.equal(result.verificationStatus, "VERIFIED");
  assert.equal(result.identityVerified, true);
});

test("builds a speaker mapping from an explicitly selected participant", () => {
  assert.deepEqual(
    buildSpeakerMappingPayload({
      participantName: "  Alex Example ",
      participantId: " participant-9 ",
      status: "VERIFIED",
      evidenceTurnIds: ["TURN_1"],
      reviewer: " Reviewer ",
    }),
    {
      participant_id: "participant-9",
      participant_name: "Alex Example",
      status: "VERIFIED",
      verification_method: "manual_audio_review",
      evidence_turn_ids: ["TURN_1"],
      reviewer: "Reviewer",
    },
  );
});

test("saves speaker mappings with the meeting ID and optimistic version", async () => {
  let request;
  const fetchImpl = async (url, options) => {
    request = { url, options };
    return response({ mapping_version: 1 });
  };

  await putSpeakerMapping(
    "meeting-a",
    "SPEAKER_00",
    { status: "VERIFIED", participant_name: "Alex" },
    4,
    { apiBase: "http://local", fetchImpl },
  );

  assert.equal(
    request.url,
    "http://local/api/meetings/meeting-a/speaker-identities/speakers/SPEAKER_00",
  );
  assert.equal(request.options.method, "PUT");
  assert.equal(
    JSON.parse(request.options.body).expected_mapping_version,
    4,
  );
});

test("saves an individual turn override without changing its speaker mapping", async () => {
  let request;
  const fetchImpl = async (url, options) => {
    request = { url, options };
    return response({ mapping_version: 2 });
  };
  await putTurnOverride(
    "meeting-b",
    "TURN_003",
    { status: "VERIFIED", participant_name: "Riley", reason: "Reviewed audio" },
    1,
    { apiBase: "http://local", fetchImpl },
  );

  assert.ok(request.url.includes("/meetings/meeting-b/"));
  assert.ok(request.url.endsWith("/turns/TURN_003"));
  assert.equal(JSON.parse(request.options.body).reason, "Reviewed audio");
});

test("can explicitly leave a turn UNKNOWN without retaining a candidate name", () => {
  const payload = buildTurnOverridePayload({
    participantName: "Old candidate",
    participantId: "candidate-id",
    status: "UNKNOWN",
    turnId: "TURN_3",
    reviewer: "",
    reason: "Insufficient evidence",
  });
  assert.equal(payload.participant_name, null);
  assert.equal(payload.participant_id, null);
  assert.equal(payload.status, "UNKNOWN");
  assert.deepEqual(payload.evidence_turn_ids, ["TURN_3"]);
});

test("requires explicit confirmation when a mapping value changes", () => {
  const existing = {
    status: "VERIFIED",
    participant_name: "Alex",
    participant_id: null,
    evidence_turn_ids: ["TURN_1"],
  };
  const correction = buildSpeakerMappingPayload({
    participantName: "Riley",
    participantId: "",
    status: "VERIFIED",
    evidenceTurnIds: ["TURN_1"],
    reviewer: "",
  });
  assert.equal(mappingNeedsConfirmation(existing, correction), true);
  assert.equal(mappingNeedsConfirmation(existing, existing), false);
});

test("formats timestamp precision and detects the exact clip end boundary", () => {
  assert.equal(formatTimestamp(124.811), "02:04");
  assert.equal(formatTimestamp(3661.9), "1:01:01");
  assert.deepEqual(
    getTurnClipBounds({ start: 5.125, end: 7.875 }),
    { start: 5.125, end: 7.875 },
  );
  assert.equal(getTurnClipBounds({ start: -0.01, end: 1 }), null);
  assert.equal(reachedClipEnd(5.5, 5.5), true);
  assert.equal(reachedClipEnd(5.49, 5.5), false);
});

test("treats every identity as UNKNOWN while the transcript hash is stale", () => {
  const turns = [
    { turn_id: "TURN_1", speaker_id: "SPEAKER_00" },
    { turn_id: "TURN_2", speaker_id: "SPEAKER_01" },
  ];
  const sidecar = {
    mapping_status: "STALE",
    speaker_mappings: {
      SPEAKER_00: { status: "VERIFIED", participant_name: "Alex" },
    },
    turn_overrides: {},
  };

  assert.equal(resolveTurnIdentity(turns[0], sidecar).displayName, "SPEAKER_00");
  assert.deepEqual(
    getSpeakerMappingCounts(turns, sidecar),
    { uniqueSpeakerCount: 2, VERIFIED: 0, UNVERIFIED: 0, UNKNOWN: 2 },
  );
});

test("surfaces API validation and version-conflict errors", async () => {
  const fetchImpl = async () => response({ detail: "Mapping version changed." }, 409);

  await assert.rejects(
    putSpeakerMapping(
      "meeting-a",
      "SPEAKER_00",
      { status: "VERIFIED" },
      0,
      { apiBase: "http://local", fetchImpl },
    ),
    (error) => (
      error instanceof SpeakerReviewApiError
      && error.status === 409
      && error.message === "Mapping version changed."
    ),
  );
});

test("surfaces network errors without treating them as empty identity data", async () => {
  const fetchImpl = async () => {
    throw new TypeError("Failed to fetch");
  };
  await assert.rejects(
    fetchSpeakerReview("meeting-a", {
      apiBase: "http://local",
      fetchImpl,
    }),
    /Failed to fetch/,
  );
});

test("meeting changes use separate identity paths and response data", async () => {
  const requests = [];
  const fetchImpl = async (url) => {
    requests.push(url);
    const meetingId = url.includes("/meeting-a/")
      ? "meeting-a"
      : "meeting-b";
    const values = reviewResponses(meetingId);
    if (url.endsWith("/transcript-turns")) return response(values.transcript);
    if (url.endsWith("/speaker-identities/status")) return response(values.status);
    return response(values.identities);
  };

  const meetingA = await fetchSpeakerReview("meeting-a", {
    apiBase: "http://local",
    fetchImpl,
  });
  const meetingB = await fetchSpeakerReview("meeting-b", {
    apiBase: "http://local",
    fetchImpl,
  });

  assert.equal(meetingA.identities.meeting_id, "meeting-a");
  assert.equal(meetingB.identities.meeting_id, "meeting-b");
  assert.ok(requests.slice(0, 3).every((url) => url.includes("/meeting-a/")));
  assert.ok(requests.slice(3).every((url) => url.includes("/meeting-b/")));
});

test("speaker-level updates retain explicit turn overrides", () => {
  const turns = [
    { turn_id: "TURN_1", speaker_id: "SPEAKER_00" },
    { turn_id: "TURN_2", speaker_id: "SPEAKER_00" },
    { turn_id: "TURN_3", speaker_id: "SPEAKER_00" },
    { turn_id: "TURN_4", speaker_id: "SPEAKER_01" },
  ];
  const sidecar = {
    mapping_status: "CURRENT",
    speaker_mappings: {},
    turn_overrides: {
      TURN_2: { status: "VERIFIED", participant_name: "Riley" },
      TURN_3: { status: "UNKNOWN" },
    },
  };

  assert.equal(countInheritedTurns("SPEAKER_00", turns, sidecar), 1);
  const ordered = sortTurnsChronologically([
    { turn_id: "TURN_2", start: 4, end: 5 },
    { turn_id: "TURN_1", start: 1, end: 2 },
  ]);
  assert.deepEqual(ordered.map((turn) => turn.turn_id), ["TURN_1", "TURN_2"]);
});

test("builds an explicit UNKNOWN speaker mapping with no participant values", () => {
  const payload = buildSpeakerMappingPayload({
    participantName: "Stale name",
    participantId: "stale-id",
    status: "UNKNOWN",
    evidenceTurnIds: ["TURN_1"],
    reviewer: "",
  });
  assert.equal(payload.participant_name, null);
  assert.equal(payload.participant_id, null);
  assert.deepEqual(payload.evidence_turn_ids, []);
});

test("does not invent a participant-roster endpoint", () => {
  const urls = getSpeakerReviewUrls("http://local", "meeting-a");
  assert.equal(urls.identities, "http://local/api/meetings/meeting-a/speaker-identities");
  assert.equal("roster" in urls, false);
  assert.throws(() => getSpeakerReviewUrls("http://local", ""), TypeError);
});
