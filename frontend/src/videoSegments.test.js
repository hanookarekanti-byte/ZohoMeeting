import assert from "node:assert/strict";
import test from "node:test";

import {
  findVideoSegmentAtTime,
  getVideoSegmentOffset,
} from "./videoSegments.js";

const segments = [
  {
    segment_index: 0,
    segment_start_seconds: 0,
    segment_end_seconds: 12.5,
  },
  {
    segment_index: 1,
    segment_start_seconds: 12.5,
    segment_end_seconds: 25,
  },
];

test("selects the segment containing a transcript timestamp", () => {
  assert.equal(findVideoSegmentAtTime(segments, 20), segments[1]);
  assert.equal(getVideoSegmentOffset(segments[1], 20), 7.5);
});

test("maps an exact boundary to the next segment", () => {
  assert.equal(findVideoSegmentAtTime(segments, 12.5), segments[1]);
});

test("returns no segment for invalid or out-of-range timestamps", () => {
  assert.equal(findVideoSegmentAtTime(segments, -1), null);
  assert.equal(findVideoSegmentAtTime(segments, 26), null);
});
