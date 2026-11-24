import assert from "node:assert/strict";
import test from "node:test";

import { getSpeakerDisplayLabel } from "./speakerLabel.js";

test("shows a real name only for a verified identity", () => {
  assert.equal(
    getSpeakerDisplayLabel({
      speaker_id: "SPEAKER_00",
      identity_status: "VERIFIED",
      participant_name: "  Alex Example  ",
    }),
    "Alex Example",
  );
  assert.equal(
    getSpeakerDisplayLabel({
      speaker_id: "SPEAKER_01",
      identity_status: "UNVERIFIED",
      participant_name: "Unverified Candidate",
    }),
    "SPEAKER_01",
  );
});

test("uses the speaker ID when older source objects lack identity fields", () => {
  assert.equal(
    getSpeakerDisplayLabel({ speaker_id: "SPEAKER_02" }),
    "SPEAKER_02",
  );
  assert.equal(getSpeakerDisplayLabel({}), "UNKNOWN");
});
