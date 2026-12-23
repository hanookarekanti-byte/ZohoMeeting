const TURN_ID_CITATION = /\[\[TURN_[A-Za-z0-9_-]+\]\]/g;
const TIMESTAMP_CITATION = /\[[^\]\r\n]*\b\d{2}:\d{2}:\d{2}\b[^\]\r\n]*\]/g;
const UNKNOWN_TIME_CITATION = /\[[^\]\r\n]*\b(?:time unknown|timestamp unavailable)\b[^\]\r\n]*\]/gi;
const CITATION = /(?:\[\[TURN_[A-Za-z0-9_-]+\]\]|\[[^\]\r\n]*\b\d{2}:\d{2}:\d{2}\b[^\]\r\n]*\]|\[[^\]\r\n]*\b(?:time unknown|timestamp unavailable)\b[^\]\r\n]*\])/i;

export function removeInlineTranscriptCitations(text) {
  let answer = String(text || "");
  const hadCitations = /\[\[TURN_[A-Za-z0-9_-]+\]\]|\[[^\]\r\n]*\b\d{2}:\d{2}:\d{2}\b[^\]\r\n]*\]|\[[^\]\r\n]*\b(?:time unknown|timestamp unavailable)\b[^\]\r\n]*\]/i.test(answer);
  const timestampAnswer = /(^|[.!?]\s+)[^.!?\r\n]*\btimestamps?\b[^.!?\r\n]*[.!?]?/gim;
  answer = answer.replace(timestampAnswer, (sentence, sentenceBreak) => (
    CITATION.test(sentence) ? sentenceBreak : sentence
  ));
  answer = answer.replace(
    /(?:\b(?:at|around|near)\s+)(?:\[\[TURN_[A-Za-z0-9_-]+\]\]|\[[^\]\r\n]*\b\d{2}:\d{2}:\d{2}\b[^\]\r\n]*\])\s*,?\s*/gi,
    "",
  );
  const cleaned = answer
    .replace(TURN_ID_CITATION, "")
    .replace(TIMESTAMP_CITATION, "")
    .replace(UNKNOWN_TIME_CITATION, "")
    .replace(/\(\s*\)/g, "")
    .replace(/[ \t]{2,}/g, " ")
    .replace(/ +([,.;!?])/g, "$1")
    .replace(/([.!?])\s*,\s*/g, "$1 ")
    .replace(/,\s*(?=[.!?]|$)/g, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  if (!cleaned && hadCitations) {
    return "The relevant discussion moments are listed below.";
  }
  return cleaned.replace(/^([a-z])/, (_, character) => character.toUpperCase());
}

export function removeInlineTranscriptSpeakerLabels(text) {
  return String(text || "")
    .replace(
      /(^|\n)\s*[A-Z][A-Za-z0-9 .'-]{0,39}:\s*/gim,
      "$1",
    )
    .trim();
}
