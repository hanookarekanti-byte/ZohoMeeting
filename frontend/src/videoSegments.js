export function findVideoSegmentAtTime(segments, seconds) {
  if (!Array.isArray(segments) || segments.length === 0) return null;

  const timestamp = Number(seconds);
  if (!Number.isFinite(timestamp) || timestamp < 0) return null;
  const matched = segments.find((segment) => (
    timestamp >= Number(segment.segment_start_seconds)
    && timestamp < Number(segment.segment_end_seconds)
  ));
  if (matched) return matched;

  const lastSegment = segments[segments.length - 1];
  return timestamp === Number(lastSegment.segment_end_seconds)
    ? lastSegment
    : null;
}

export function getVideoSegmentOffset(segment, seconds) {
  if (!segment) return Number(seconds) || 0;
  return Math.max(
    0,
    Number(seconds) - Number(segment.segment_start_seconds),
  );
}
