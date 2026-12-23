const ANONYMOUS_SPEAKER_LABEL = "Participant speaking";

function isUsableSpeakerName(value) {
  if (typeof value !== "string") return false;
  const name = value.trim();
  return Boolean(
    name
    && !/^(?:speaker(?:\s+\d+)?|unknown|unidentified speaker|participant speaking)$/i.test(name)
    && !/^(?:PIPELINE_)?SPEAKER_[A-Z0-9_-]+$/i.test(name),
  );
}

export function getSpeakerDisplayLabel(source) {
  if (typeof source?.speaker_name === "string" && isUsableSpeakerName(source.speaker_name)) {
    return source.speaker_name.trim();
  }

  if (Array.isArray(source?.speaker_name)) {
    const names = source.speaker_name.filter(isUsableSpeakerName).map((name) => name.trim());
    if (names.length > 0) return [...new Set(names)].join(", ");
  }

  if (source?.identity_status === "VERIFIED") {
    if (isUsableSpeakerName(source.participant_name)) {
      return source.participant_name.trim();
    }
    if (isUsableSpeakerName(source.display_name)) {
      return source.display_name.trim();
    }
  }

  return ANONYMOUS_SPEAKER_LABEL;
}
