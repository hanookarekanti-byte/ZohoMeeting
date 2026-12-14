import assert from "node:assert/strict";
import test from "node:test";
import { removeInlineTranscriptCitations } from "./chatPresentation.js";

test("removes internal turn IDs and readable transcript citation labels", () => {
  assert.equal(
    removeInlineTranscriptCitations(
      "Malavika shared a project update. [[TURN_000001]] "
      + "[Meeting fc00db | 00:05:36 | Malavika]",
    ),
    "Malavika shared a project update.",
  );
});

test("turns timestamp-marker answers into plain discussion summaries", () => {
  assert.equal(
    removeInlineTranscriptCitations(
      "The important discussion timestamps were "
      + "[Meeting fc00db | 00:05:36 | Malavika] to "
      + "[Meeting fc00db | 00:19:58 | Speaker]. "
      + "At [Meeting fc00db | 00:05:36 | Malavika], "
      + "she described her project update. ([[TURN_000001]])",
    ),
    "She described her project update.",
  );
});

test("keeps neighboring sentences intact while removing a timestamp-only sentence", () => {
  assert.equal(
    removeInlineTranscriptCitations(
      "The call covered project updates. The key timestamps were "
      + "[00:05:36 | Malavika] to [00:19:58 | Speaker]. "
      + "Malavika explained the project status. [[TURN_000001]]",
    ),
    "The call covered project updates. Malavika explained the project status.",
  );
});
