import assert from "node:assert/strict";
import test from "node:test";

import { getSpeakerDisplayLabel } from "./speakerLabel.js";

test("shows transcript names and verified identities without exposing generated labels", () => {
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
    "Participant speaking",
  );
  assert.equal(
    getSpeakerDisplayLabel({ speaker_name: "Speaker 4", speaker_id: "SPEAKER_03" }),
    "Participant speaking",
  );
  assert.equal(
    getSpeakerDisplayLabel({ speaker_name: "SPEAKER_03" }),
    "Participant speaking",
  );
  assert.equal(
    getSpeakerDisplayLabel({ speaker_name: "Malavika" }),
    "Malavika",
  );
});

test("uses a neutral label when source identity is unavailable", () => {
  assert.equal(
    getSpeakerDisplayLabel({ speaker_id: "SPEAKER_02" }),
    "Participant speaking",
  );
  assert.equal(getSpeakerDisplayLabel({}), "Participant speaking");
});
