export function getSpeakerDisplayLabel(source) {
  if (
    source?.identity_status === "VERIFIED"
    && (
      (typeof source.participant_name === "string" && source.participant_name.trim())
      || (typeof source.display_name === "string" && source.display_name.trim())
    )
  ) {
    return (
      typeof source.participant_name === "string" && source.participant_name.trim()
        ? source.participant_name.trim()
        : source.display_name.trim()
    );
  }

  return String(source?.speaker_id || "").trim() || "UNKNOWN";
}
