export const API_BASE = (
  import.meta.env?.VITE_API_BASE_URL || "http://127.0.0.1:8001"
).replace(/\/+$/, "");

export class SpeakerReviewApiError extends Error {
  constructor(status, message) {
    super(message);
    this.name = "SpeakerReviewApiError";
    this.status = status;
  }
}

export function getSpeakerReviewUrls(apiBase, meetingId) {
  if (!meetingId) {
    throw new TypeError("A meeting ID is required.");
  }
  const encodedMeetingId = encodeURIComponent(String(meetingId));
  const meetingPath = `${apiBase}/api/meetings/${encodedMeetingId}`;
  return {
    transcript: `${meetingPath}/transcript-turns`,
    identities: `${meetingPath}/speaker-identities`,
    status: `${meetingPath}/speaker-identities/status`,
  };
}

async function requestJson(fetchImpl, url, options = {}) {
  const response = await fetchImpl(url, options);
  let data;
  try {
    data = await response.json();
  } catch {
    throw new SpeakerReviewApiError(
      response.status,
      "The backend returned an invalid response.",
    );
  }

  if (!response.ok) {
    throw new SpeakerReviewApiError(
      response.status,
      data?.detail || `Request failed with status ${response.status}.`,
    );
  }
  return data;
}

export async function fetchSpeakerReview(
  meetingId,
  { apiBase = API_BASE, fetchImpl = fetch, signal } = {},
) {
  const urls = getSpeakerReviewUrls(apiBase, meetingId);
  const options = signal ? { signal } : {};
  const [transcript, identities, status] = await Promise.all([
    requestJson(fetchImpl, urls.transcript, options),
    requestJson(fetchImpl, urls.identities, options),
    requestJson(fetchImpl, urls.status, options),
  ]);
  if (
    transcript.meeting_id !== meetingId
    || identities.meeting_id !== meetingId
    || status.meeting_id !== meetingId
  ) {
    throw new SpeakerReviewApiError(
      409,
      "The backend returned identity data for a different meeting.",
    );
  }
  if (
    identities.mapping_version !== status.mapping_version
    || identities.transcript_sha256 !== status.transcript_sha256
    || identities.current_transcript_sha256 !== transcript.transcript_sha256
    || status.current_transcript_sha256 !== transcript.transcript_sha256
  ) {
    throw new SpeakerReviewApiError(
      409,
      "Meeting identity data changed while it was loading. Refresh and retry.",
    );
  }
  if (!Array.isArray(transcript.turns)) {
    throw new SpeakerReviewApiError(
      502,
      "The backend returned an invalid transcript-turn list.",
    );
  }
  return { transcript, identities, status };
}

function putJson(fetchImpl, url, payload) {
  return requestJson(fetchImpl, url, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function putSpeakerMapping(
  meetingId,
  speakerId,
  mapping,
  expectedMappingVersion,
  { apiBase = API_BASE, fetchImpl = fetch } = {},
) {
  const url = `${apiBase}/api/meetings/${encodeURIComponent(String(meetingId))}`
    + `/speaker-identities/speakers/${encodeURIComponent(String(speakerId))}`;
  return putJson(fetchImpl, url, {
    ...mapping,
    expected_mapping_version: expectedMappingVersion,
  });
}

export function putTurnOverride(
  meetingId,
  turnId,
  mapping,
  expectedMappingVersion,
  { apiBase = API_BASE, fetchImpl = fetch } = {},
) {
  const url = `${apiBase}/api/meetings/${encodeURIComponent(String(meetingId))}`
    + `/speaker-identities/turns/${encodeURIComponent(String(turnId))}`;
  return putJson(fetchImpl, url, {
    ...mapping,
    expected_mapping_version: expectedMappingVersion,
  });
}

export function deleteTurnOverride(
  meetingId,
  turnId,
  { confirm, reason, expectedMappingVersion },
  { apiBase = API_BASE, fetchImpl = fetch } = {},
) {
  const url = `${apiBase}/api/meetings/${encodeURIComponent(String(meetingId))}`
    + `/speaker-identities/turns/${encodeURIComponent(String(turnId))}`;
  return requestJson(fetchImpl, url, {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      confirm,
      reason,
      expected_mapping_version: expectedMappingVersion,
    }),
  });
}

export function revalidateSpeakerMappings(
  meetingId,
  { confirmMappingsReviewed, reason, expectedMappingVersion },
  { apiBase = API_BASE, fetchImpl = fetch } = {},
) {
  const url = `${apiBase}/api/meetings/${encodeURIComponent(String(meetingId))}`
    + "/speaker-identities/revalidate";
  return requestJson(fetchImpl, url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      confirm_mappings_reviewed: confirmMappingsReviewed,
      expected_mapping_version: expectedMappingVersion,
      reason,
    }),
  });
}
