export function sortTurnsChronologically(turns) {
  return [...turns].sort((left, right) => (
    Number(left.start) - Number(right.start)
    || Number(left.end) - Number(right.end)
    || String(left.turn_id).localeCompare(String(right.turn_id))
  ));
}

export function resolveTurnIdentity(turn, sidecar) {
  const speakerId = String(turn?.speaker_id || "UNKNOWN");
  const fallback = {
    displayName: speakerId,
    candidateName: null,
    participantId: null,
    verificationStatus: "UNKNOWN",
    identityVerified: false,
  };
  if (!turn || sidecar?.mapping_status !== "CURRENT") return fallback;

  const speakerMapping = sidecar.speaker_mappings?.[speakerId];
  const turnMapping = sidecar.turn_overrides?.[turn.turn_id];
  let selected = null;
  if (turnMapping?.status === "VERIFIED") {
    selected = turnMapping;
  } else if (turnMapping?.status === "UNKNOWN") {
    return fallback;
  } else if (speakerMapping?.status === "VERIFIED") {
    selected = speakerMapping;
  } else if (turnMapping?.status === "UNVERIFIED") {
    selected = turnMapping;
  } else if (speakerMapping?.status === "UNVERIFIED") {
    selected = speakerMapping;
  }
  if (!selected) return fallback;

  if (selected.status === "VERIFIED") {
    return {
      displayName: selected.participant_name || speakerId,
      candidateName: null,
      participantId: selected.participant_id || null,
      verificationStatus: "VERIFIED",
      identityVerified: true,
    };
  }
  if (selected.status === "UNVERIFIED") {
    return {
      ...fallback,
      candidateName: selected.participant_name || null,
      participantId: selected.participant_id || null,
      verificationStatus: "UNVERIFIED",
    };
  }
  return fallback;
}

export function getSpeakerMappingCounts(turns, sidecar) {
  const speakerIds = new Set(
    turns.map((turn) => String(turn.speaker_id || "UNKNOWN")),
  );
  const counts = { VERIFIED: 0, UNVERIFIED: 0, UNKNOWN: 0 };
  for (const speakerId of speakerIds) {
    const status = sidecar?.mapping_status === "CURRENT"
      ? sidecar.speaker_mappings?.[speakerId]?.status || "UNKNOWN"
      : "UNKNOWN";
    const countStatus = ["VERIFIED", "UNVERIFIED", "UNKNOWN"].includes(status)
      ? status
      : "UNKNOWN";
    counts[countStatus] += 1;
  }
  return { uniqueSpeakerCount: speakerIds.size, ...counts };
}

export function countInheritedTurns(speakerId, turns, sidecar) {
  return turns.filter((turn) => {
    if (turn.speaker_id !== speakerId) return false;
    const override = sidecar?.mapping_status === "CURRENT"
      ? sidecar.turn_overrides?.[turn.turn_id]
      : null;
    return !["VERIFIED", "UNKNOWN"].includes(override?.status);
  }).length;
}

export function buildSpeakerMappingPayload({
  participantName,
  participantId,
  status,
  evidenceTurnIds,
  reviewer,
}) {
  const isUnknown = status === "UNKNOWN";
  const cleanName = typeof participantName === "string"
    ? participantName.trim()
    : "";
  const cleanId = typeof participantId === "string"
    ? participantId.trim()
    : "";
  const cleanReviewer = typeof reviewer === "string" ? reviewer.trim() : "";
  return {
    participant_id: isUnknown ? null : cleanId || null,
    participant_name: isUnknown ? null : cleanName || null,
    status,
    verification_method: "manual_audio_review",
    evidence_turn_ids: isUnknown
      ? []
      : Array.isArray(evidenceTurnIds)
        ? evidenceTurnIds
        : [],
    reviewer: cleanReviewer || null,
  };
}

export function buildTurnOverridePayload({
  participantName,
  participantId,
  status,
  turnId,
  reviewer,
  reason,
}) {
  const isUnknown = status === "UNKNOWN";
  const cleanName = typeof participantName === "string"
    ? participantName.trim()
    : "";
  const cleanId = typeof participantId === "string"
    ? participantId.trim()
    : "";
  const cleanReviewer = typeof reviewer === "string" ? reviewer.trim() : "";
  const cleanReason = typeof reason === "string" ? reason.trim() : "";
  return {
    participant_id: isUnknown ? null : cleanId || null,
    participant_name: isUnknown ? null : cleanName || null,
    status,
    verification_method: "manual_audio_review",
    evidence_turn_ids: [turnId],
    reviewer: cleanReviewer || null,
    reason: cleanReason,
  };
}

export function mappingNeedsConfirmation(existing, proposed) {
  if (!existing) return false;
  return existing.status !== proposed.status
    || (existing.participant_name || null) !== proposed.participant_name
    || (existing.participant_id || null) !== proposed.participant_id
    || JSON.stringify(existing.evidence_turn_ids || [])
      !== JSON.stringify(proposed.evidence_turn_ids || []);
}

export function formatTimestamp(value) {
  const seconds = Number(value);
  if (!Number.isFinite(seconds) || seconds < 0) return "--:--";
  const wholeSeconds = Math.floor(seconds);
  const minutes = Math.floor(wholeSeconds / 60);
  const remainder = String(wholeSeconds % 60).padStart(2, "0");
  const hours = Math.floor(minutes / 60);
  const remainingMinutes = String(minutes % 60).padStart(2, "0");
  return hours > 0
    ? `${hours}:${remainingMinutes}:${remainder}`
    : `${remainingMinutes}:${remainder}`;
}

export function getTurnClipBounds(turn) {
  const start = Number(turn?.start);
  const end = Number(turn?.end);
  if (!Number.isFinite(start) || start < 0 || !Number.isFinite(end) || end < start) {
    return null;
  }
  return { start, end };
}

export function reachedClipEnd(currentTime, endTime) {
  return Number.isFinite(Number(currentTime))
    && Number.isFinite(Number(endTime))
    && Number(currentTime) >= Number(endTime);
}
