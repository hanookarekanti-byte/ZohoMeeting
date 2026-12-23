import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Trash2,
  UserRound,
  Volume2,
  X,
} from "lucide-react";
import {
  deleteTurnOverride,
  fetchSpeakerReview,
  putSpeakerMapping,
  putTurnOverride,
  revalidateSpeakerMappings,
} from "./speakerReviewApi.js";
import {
  buildSpeakerMappingPayload,
  buildTurnOverridePayload,
  countInheritedTurns,
  formatTimestamp,
  getSpeakerMappingCounts,
  getTurnClipBounds,
  mappingNeedsConfirmation,
  reachedClipEnd,
  resolveTurnIdentity,
  sortTurnsChronologically,
} from "./speakerReviewModel.js";

const EMPTY_TURNS = Object.freeze([]);

function getErrorMessage(error) {
  if (error?.name === "AbortError") return "";
  return error instanceof Error ? error.message : "The request failed.";
}

function mappingDescription(mapping) {
  if (!mapping) return "No mapping";
  if (mapping.status === "UNKNOWN") return "UNKNOWN";
  return [
    mapping.participant_name || mapping.participant_id || "Participant not named",
    mapping.status,
  ].join(" · ");
}

function SpeakerReviewView({ meeting, onClose, fetchImpl = fetch }) {
  const meetingId = meeting?.id;
  const [reviewData, setReviewData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [actionError, setActionError] = useState("");
  const [notice, setNotice] = useState("");
  const [refreshVersion, setRefreshVersion] = useState(0);
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [speakerFilter, setSpeakerFilter] = useState("ALL");
  const [editor, setEditor] = useState(null);
  const [form, setForm] = useState({
    participantName: "",
    participantId: "",
    status: "UNKNOWN",
    reviewer: "",
    reason: "",
  });
  const [evidenceTurnIds, setEvidenceTurnIds] = useState([]);
  const [correctionConfirmed, setCorrectionConfirmed] = useState(false);
  const [pendingRemoval, setPendingRemoval] = useState(null);
  const [removalReason, setRemovalReason] = useState("");
  const [removalConfirmed, setRemovalConfirmed] = useState(false);
  const [revalidationReason, setRevalidationReason] = useState("");
  const [revalidationConfirmed, setRevalidationConfirmed] = useState(false);
  const [sourceFile, setSourceFile] = useState(null);
  const [sourceUrl, setSourceUrl] = useState("");
  const [sourceConfirmed, setSourceConfirmed] = useState(false);
  const [focusedTurnId, setFocusedTurnId] = useState(null);
  const [activeTurnId, setActiveTurnId] = useState(null);
  const [pendingPlaybackTurnId, setPendingPlaybackTurnId] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [playbackError, setPlaybackError] = useState("");

  const mediaRef = useRef(null);
  const fileInputRef = useRef(null);
  const sourceUrlRef = useRef("");

  useEffect(() => {
    if (!meetingId) return undefined;
    const controller = new AbortController();

    fetchSpeakerReview(meetingId, {
      signal: controller.signal,
      fetchImpl,
    })
      .then((result) => {
        setReviewData(result);
        setLoadError("");
      })
      .catch((error) => {
        if (error?.name !== "AbortError") {
          setReviewData(null);
          setLoadError(getErrorMessage(error));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [meetingId, refreshVersion, fetchImpl]);

  useEffect(() => {
    return () => {
      if (sourceUrlRef.current) URL.revokeObjectURL(sourceUrlRef.current);
    };
  }, []);

  const transcriptTurns = reviewData?.transcript?.turns ?? EMPTY_TURNS;
  const turns = useMemo(
    () => sortTurnsChronologically(transcriptTurns),
    [transcriptTurns],
  );
  const sidecar = reviewData?.identities;
  const status = reviewData?.status;
  const speakerIds = useMemo(
    () => [...new Set(turns.map((turn) => turn.speaker_id))].sort(),
    [turns],
  );
  const mappingCounts = useMemo(
    () => getSpeakerMappingCounts(turns, sidecar),
    [turns, sidecar],
  );
  const turnById = useMemo(
    () => new Map(turns.map((turn) => [turn.turn_id, turn])),
    [turns],
  );
  const isStale = (
    status?.mapping_status === "STALE"
    || sidecar?.mapping_status === "STALE"
  );
  const transcriptHashValid = Boolean(
    reviewData
    && !isStale
    && sidecar?.current_transcript_sha256
      === reviewData.transcript.transcript_sha256
    && status?.current_transcript_sha256
      === reviewData.transcript.transcript_sha256,
  );

  const filteredTurns = useMemo(() => turns.filter((turn) => {
    if (speakerFilter !== "ALL" && turn.speaker_id !== speakerFilter) return false;
    if (statusFilter === "ALL") return true;
    return resolveTurnIdentity(turn, sidecar).verificationStatus === statusFilter;
  }), [turns, sidecar, speakerFilter, statusFilter]);
  const focusedTurnIndex = filteredTurns.findIndex(
    (turn) => turn.turn_id === focusedTurnId,
  );
  const activeTurn = activeTurnId ? turnById.get(activeTurnId) : null;
  const selectedEditorTurn = editor ? turnById.get(editor.turnId) : null;
  const existingMapping = editor
    ? editor.kind === "speaker"
      ? sidecar?.speaker_mappings?.[editor.speakerId]
      : sidecar?.turn_overrides?.[editor.turnId]
    : null;
  const draftMapping = editor?.kind === "speaker"
    ? buildSpeakerMappingPayload({
      ...form,
      evidenceTurnIds,
    })
    : editor?.kind === "turn"
      ? buildTurnOverridePayload({
        ...form,
        turnId: editor.turnId,
      })
      : null;
  const correctionNeedsConfirmation = mappingNeedsConfirmation(
    existingMapping,
    draftMapping,
  );
  const hasParticipant = form.status === "UNKNOWN"
    || form.participantName.trim()
    || form.participantId.trim();
  const hasEvidence = form.status === "UNKNOWN"
    || editor?.kind === "turn"
    || evidenceTurnIds.length > 0;
  const hasReason = editor?.kind !== "turn" || form.reason.trim().length > 0;
  const canSaveMapping = Boolean(
    editor
    && hasParticipant
    && hasEvidence
    && hasReason
    && (!correctionNeedsConfirmation || correctionConfirmed)
    && !saving,
  );
  const removableTurn = pendingRemoval
    ? turnById.get(pendingRemoval.turnId)
    : null;

  async function reloadData() {
    setLoading(true);
    setLoadError("");
    setActionError("");
    setEditor(null);
    setPendingRemoval(null);
    setRefreshVersion((value) => value + 1);
  }

  function openEditor(kind, turn) {
    const current = kind === "speaker"
      ? sidecar?.speaker_mappings?.[turn.speaker_id]
      : sidecar?.turn_overrides?.[turn.turn_id];
    const validTurnIds = new Set(turns.map((item) => item.turn_id));
    const existingEvidence = (current?.evidence_turn_ids || [])
      .filter((turnId) => validTurnIds.has(turnId));
    setEditor({ kind, turnId: turn.turn_id, speakerId: turn.speaker_id });
    setForm({
      participantName: current?.participant_name || "",
      participantId: current?.participant_id || "",
      status: current?.status || "UNKNOWN",
      reviewer: current?.reviewer || "",
      reason: current?.reason || "",
    });
    setEvidenceTurnIds(
      existingEvidence.length > 0 ? existingEvidence : [turn.turn_id],
    );
    setCorrectionConfirmed(false);
    setActionError("");
    setNotice("");
    setFocusedTurnId(turn.turn_id);
  }

  function closeEditor() {
    setEditor(null);
    setCorrectionConfirmed(false);
  }

  function updateForm(field, value) {
    setForm((current) => ({ ...current, [field]: value }));
    setCorrectionConfirmed(false);
  }

  function toggleEvidence(turnId) {
    setEvidenceTurnIds((current) => (
      current.includes(turnId)
        ? current.filter((value) => value !== turnId)
        : [...current, turnId]
    ));
    setCorrectionConfirmed(false);
  }

  async function saveMapping(event) {
    event.preventDefault();
    if (!editor || !draftMapping || !sidecar) return;
    setSaving(true);
    setActionError("");
    setNotice("");
    try {
      if (editor.kind === "speaker") {
        await putSpeakerMapping(
          meetingId,
          editor.speakerId,
          draftMapping,
          sidecar.mapping_version,
          { fetchImpl },
        );
        const inheritedCount = countInheritedTurns(
          editor.speakerId,
          turns,
          sidecar,
        );
        setNotice(
          `Saved ${editor.speakerId}. ${inheritedCount} turn(s) will inherit this mapping unless a verified turn override applies.`,
        );
      } else {
        await putTurnOverride(
          meetingId,
          editor.turnId,
          draftMapping,
          sidecar.mapping_version,
          { fetchImpl },
        );
        setNotice(`Saved turn override for ${editor.turnId}.`);
      }
      closeEditor();
      await reloadData();
    } catch (error) {
      if (error?.status === 409) {
        setNotice(
          "The mapping or transcript changed on the server. Latest data is being loaded; review it before retrying.",
        );
        await reloadData();
      } else {
        setActionError(getErrorMessage(error));
      }
    } finally {
      setSaving(false);
    }
  }

  function requestTurnOverrideRemoval(turn) {
    const current = sidecar?.turn_overrides?.[turn.turn_id];
    if (!current) return;
    setPendingRemoval({ turnId: turn.turn_id });
    setRemovalReason("");
    setRemovalConfirmed(false);
    setActionError("");
  }

  async function confirmTurnOverrideRemoval(event) {
    event.preventDefault();
    if (!pendingRemoval || !sidecar) return;
    setSaving(true);
    setActionError("");
    try {
      await deleteTurnOverride(
        meetingId,
        pendingRemoval.turnId,
        {
          confirm: true,
          reason: removalReason.trim(),
          expectedMappingVersion: sidecar.mapping_version,
        },
        { fetchImpl },
      );
      setPendingRemoval(null);
      setNotice(`Removed the override for ${pendingRemoval.turnId}.`);
      await reloadData();
    } catch (error) {
      if (error?.status === 409) {
        setNotice(
          "The mapping or transcript changed on the server. Latest data is being loaded; review it before retrying.",
        );
        await reloadData();
      } else {
        setActionError(getErrorMessage(error));
      }
    } finally {
      setSaving(false);
    }
  }

  async function revalidateMappings(event) {
    event.preventDefault();
    if (!sidecar || !revalidationConfirmed || !revalidationReason.trim()) return;
    setSaving(true);
    setActionError("");
    setNotice("");
    try {
      await revalidateSpeakerMappings(
        meetingId,
        {
          confirmMappingsReviewed: true,
          reason: revalidationReason.trim(),
          expectedMappingVersion: sidecar.mapping_version,
        },
        { fetchImpl },
      );
      setRevalidationConfirmed(false);
      setRevalidationReason("");
      setNotice("Mappings revalidated against the current transcript.");
      await reloadData();
    } catch (error) {
      if (error?.status === 409) {
        setNotice(
          "Revalidation failed because the transcript or mapping changed. Latest data is being loaded.",
        );
        await reloadData();
      } else {
        setActionError(getErrorMessage(error));
      }
    } finally {
      setSaving(false);
    }
  }

  async function startClip(turn) {
    if (!turn || !sourceUrl || !sourceConfirmed) {
      setPlaybackError(
        "Choose and confirm this meeting's original recording before playback.",
      );
      return;
    }
    const clipBounds = getTurnClipBounds(turn);
    if (!clipBounds) {
      setPlaybackError("This turn does not have a valid timestamp interval.");
      return;
    }
    const { start, end } = clipBounds;
    setPlaybackError("");
    setFocusedTurnId(turn.turn_id);
    setActiveTurnId(turn.turn_id);
    const media = mediaRef.current;
    if (!media || media.readyState < 1) {
      setPendingPlaybackTurnId(turn.turn_id);
      return;
    }
    if (Number.isFinite(media.duration) && end > media.duration + 0.02) {
      setPlaybackError(
        "The selected source file is shorter than this transcript interval.",
      );
      setActiveTurnId(null);
      return;
    }
    media.currentTime = start;
    setCurrentTime(start);
    try {
      await media.play();
      setIsPlaying(true);
    } catch {
      setIsPlaying(false);
      setPlaybackError(
        "This browser could not play the selected source file.",
      );
    }
  }

  async function toggleClip(turn) {
    const media = mediaRef.current;
    if (activeTurnId === turn.turn_id && isPlaying) {
      media?.pause();
      setIsPlaying(false);
      return;
    }
    if (
      activeTurnId === turn.turn_id
      && media
      && currentTime >= Number(turn.start)
      && currentTime < Number(turn.end)
      && sourceUrl
    ) {
      try {
        await media.play();
        setIsPlaying(true);
      } catch {
        setPlaybackError("This browser could not resume playback.");
      }
      return;
    }
    await startClip(turn);
  }

  function stopAtTurnEnd(media, turn) {
    const end = Number(turn.end);
    media.pause();
    if (media.currentTime > end) media.currentTime = end;
    setCurrentTime(end);
    setIsPlaying(false);
  }

  function handleTimeUpdate() {
    const media = mediaRef.current;
    setCurrentTime(media?.currentTime || 0);
    const turn = activeTurnId ? turnById.get(activeTurnId) : null;
    if (!media || !turn) return;
    if (media.currentTime < Number(turn.start)) {
      media.currentTime = Number(turn.start);
      setCurrentTime(Number(turn.start));
    } else if (reachedClipEnd(media.currentTime, Number(turn.end))) {
      stopAtTurnEnd(media, turn);
    }
  }

  function handleLoadedMetadata() {
    if (!pendingPlaybackTurnId) return;
    const turn = turnById.get(pendingPlaybackTurnId);
    setPendingPlaybackTurnId(null);
    if (turn) void startClip(turn);
  }

  useEffect(() => {
    if (!isPlaying || !activeTurn) return undefined;
    const timer = setInterval(() => {
      const media = mediaRef.current;
      if (!media) return;
      setCurrentTime(media.currentTime);
      if (reachedClipEnd(media.currentTime, Number(activeTurn.end))) {
        stopAtTurnEnd(media, activeTurn);
      } else if (media.currentTime < Number(activeTurn.start)) {
        media.currentTime = Number(activeTurn.start);
        setCurrentTime(Number(activeTurn.start));
      }
    }, 25);
    return () => clearInterval(timer);
  }, [isPlaying, activeTurn]);

  function moveFocus(offset) {
    if (filteredTurns.length === 0) return;
    const start = focusedTurnIndex < 0 ? 0 : focusedTurnIndex;
    const nextIndex = Math.max(
      0,
      Math.min(filteredTurns.length - 1, start + offset),
    );
    const nextTurn = filteredTurns[nextIndex];
    setFocusedTurnId(nextTurn.turn_id);
    document.getElementById(`speaker-turn-${nextTurn.turn_id}`)
      ?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  if (!meetingId) {
    return (
      <section className="speaker-review-panel">
        <div className="speaker-review-error" role="alert">
          Select a meeting to review speaker identities.
        </div>
      </section>
    );
  }

  if (loading) {
    return (
      <section className="speaker-review-panel" aria-live="polite">
        <p className="speaker-review-loading">Loading transcript and identity data…</p>
      </section>
    );
  }

  if (loadError || !reviewData) {
    return (
      <section className="speaker-review-panel">
        <div className="speaker-review-header">
          <div>
            <p className="speaker-review-eyebrow">MANUAL CALIBRATION</p>
            <h1>Speaker review</h1>
          </div>
          <button type="button" className="review-secondary-button" onClick={onClose}>
            <X size={16} /> Back to chat
          </button>
        </div>
        <div className="speaker-review-error" role="alert">
          {loadError || "Speaker review data is unavailable."}
        </div>
        <button
          type="button"
          className="review-secondary-button"
          onClick={() => setRefreshVersion((value) => value + 1)}
        >
          <RefreshCw size={15} /> Retry
        </button>
      </section>
    );
  }

  return (
    <section className="speaker-review-panel">
      <div className="speaker-review-header">
        <div>
          <p className="speaker-review-eyebrow">MANUAL CALIBRATION</p>
          <h1>Speaker review</h1>
          <p className="speaker-review-meeting">
            {meeting.title || "Meeting"} <span>·</span> <code>{meetingId}</code>
          </p>
        </div>
        <button type="button" className="review-secondary-button" onClick={onClose}>
          <X size={16} /> Back to chat
        </button>
      </div>

      <div className="speaker-review-summary" aria-label="Speaker review summary">
        <div className="review-stat">
          <strong>{turns.length}</strong><span>Speaker turns</span>
        </div>
        <div className="review-stat">
          <strong>{mappingCounts.uniqueSpeakerCount}</strong><span>Speaker IDs</span>
        </div>
        <div className="review-stat verified">
          <strong>{mappingCounts.VERIFIED}</strong><span>Verified mappings</span>
        </div>
        <div className="review-stat unverified">
          <strong>{mappingCounts.UNVERIFIED}</strong><span>Unverified mappings</span>
        </div>
        <div className="review-stat unknown">
          <strong>{mappingCounts.UNKNOWN}</strong><span>Unknown mappings</span>
        </div>
        <div className={`review-hash-status ${transcriptHashValid ? "current" : "stale"}`}>
          {transcriptHashValid ? <ShieldCheck size={17} /> : <AlertTriangle size={17} />}
          <span>{transcriptHashValid ? "Transcript hash valid" : "Transcript hash stale"}</span>
        </div>
      </div>

      <div className="review-hash-row">
        <span>Transcript SHA-256</span>
        <code>{reviewData.transcript.transcript_sha256}</code>
        <span>Mapping version {sidecar.mapping_version}</span>
      </div>

      {isStale && (
        <div className="speaker-review-warning" role="alert">
          <AlertTriangle size={18} />
          <div>
            <strong>Identity mappings are stale and are not being applied.</strong>
            <p>
              The transcript hash changed. Review or correct the mappings below,
              then explicitly revalidate them. Unverified names remain candidates.
            </p>
          </div>
        </div>
      )}

      {notice && <div className="speaker-review-notice" role="status">{notice}</div>}
      {actionError && <div className="speaker-review-error" role="alert">{actionError}</div>}

      {isStale && (
        <form className="revalidation-form" onSubmit={revalidateMappings}>
          <label>
            <input
              type="checkbox"
              checked={revalidationConfirmed}
              onChange={(event) => setRevalidationConfirmed(event.target.checked)}
            />
            I reviewed the current mappings against this transcript.
          </label>
          <input
            type="text"
            value={revalidationReason}
            onChange={(event) => setRevalidationReason(event.target.value)}
            placeholder="Reason for revalidation"
            maxLength={200}
            aria-label="Reason for revalidation"
          />
          <button
            type="submit"
            className="review-primary-button"
            disabled={
              saving || !revalidationConfirmed || !revalidationReason.trim()
            }
          >
            Revalidate mappings
          </button>
        </form>
      )}

      <div className="speaker-review-tools">
        <div className="review-filter-group">
          <label>
            Status
            <select
              value={statusFilter}
              onChange={(event) => setStatusFilter(event.target.value)}
            >
              <option value="ALL">All turns</option>
              <option value="UNVERIFIED">Unverified turns</option>
              <option value="VERIFIED">Verified turns</option>
              <option value="UNKNOWN">Unknown turns</option>
            </select>
          </label>
          <label>
            Speaker
            <select
              value={speakerFilter}
              onChange={(event) => setSpeakerFilter(event.target.value)}
            >
              <option value="ALL">All speakers</option>
              {speakerIds.map((speakerId) => (
                <option key={speakerId} value={speakerId}>{speakerId}</option>
              ))}
            </select>
          </label>
        </div>
        <div className="review-sequence-controls">
          <button
            type="button"
            className="review-secondary-button"
            disabled={filteredTurns.length === 0 || focusedTurnIndex <= 0}
            onClick={() => moveFocus(-1)}
            aria-label="Previous turn"
          >
            <ChevronLeft size={16} /> Previous
          </button>
          <span>
            {focusedTurnIndex >= 0 ? focusedTurnIndex + 1 : 0}
            {" / "}
            {filteredTurns.length}
          </span>
          <button
            type="button"
            className="review-secondary-button"
            disabled={
              filteredTurns.length === 0
              || focusedTurnIndex >= filteredTurns.length - 1
            }
            onClick={() => moveFocus(1)}
            aria-label="Next turn"
          >
            Next <ChevronRight size={16} />
          </button>
        </div>
      </div>

      <section className="review-audio-panel" aria-label="Source recording playback">
        <div className="review-audio-heading">
          <div>
            <strong><Volume2 size={17} /> Turn audio review</strong>
            <p>
              Select the original recording from this device. It is played locally
              and is not uploaded.
            </p>
          </div>
          <button
            type="button"
            className="review-secondary-button"
            onClick={() => fileInputRef.current?.click()}
          >
            <UserRound size={15} /> Choose source file
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="video/mp4,.mp4"
            className="visually-hidden"
            onChange={(event) => {
              const file = event.target.files?.[0] || null;
              if (file) {
                if (sourceUrlRef.current) {
                  URL.revokeObjectURL(sourceUrlRef.current);
                }
                const nextUrl = URL.createObjectURL(file);
                sourceUrlRef.current = nextUrl;
                mediaRef.current?.pause();
                setSourceFile(file);
                setSourceUrl(nextUrl);
                setSourceConfirmed(false);
                setActiveTurnId(null);
                setPendingPlaybackTurnId(null);
                setIsPlaying(false);
                setCurrentTime(0);
                setPlaybackError("");
              }
              event.target.value = "";
            }}
          />
        </div>
        {sourceFile && (
          <div className="review-source-confirm">
            <span>{sourceFile.name}</span>
            <label>
              <input
                type="checkbox"
                checked={sourceConfirmed}
                onChange={(event) => setSourceConfirmed(event.target.checked)}
              />
              I confirm this is the original recording for this meeting.
            </label>
          </div>
        )}
        {sourceUrl && (
          <video
            ref={mediaRef}
            className="review-source-player"
            src={sourceUrl}
            preload="metadata"
            playsInline
            onLoadedMetadata={handleLoadedMetadata}
            onTimeUpdate={handleTimeUpdate}
            onPlay={() => setIsPlaying(true)}
            onPause={() => setIsPlaying(false)}
            onError={() => setPlaybackError("The selected source file could not be decoded.")}
            aria-label={`Local source recording for ${meeting.title || meetingId}`}
          />
        )}
        <div className="review-playback-position">
          {activeTurn
            ? `${activeTurn.turn_id} · ${formatTimestamp(currentTime)} / ${formatTimestamp(activeTurn.end)}`
            : "No turn playing"}
          {activeTurn?.overlap && (
            <span>Overlapping diarized interval; other speech may also be heard.</span>
          )}
        </div>
        {playbackError && <p className="review-playback-error" role="alert">{playbackError}</p>}
      </section>

      {!turns.length ? (
        <div className="speaker-review-empty">
          No diarized turns are available for this meeting.
        </div>
      ) : (
        <div className="speaker-review-content">
          <section className="review-turn-list" aria-label="Diarized speaker turns">
            {filteredTurns.map((turn) => {
              const resolved = resolveTurnIdentity(turn, sidecar);
              const turnOverride = sidecar.turn_overrides?.[turn.turn_id];
              const isActive = activeTurnId === turn.turn_id;
              return (
                <article
                  className={`review-turn-card ${focusedTurnId === turn.turn_id ? "focused" : ""}`}
                  id={`speaker-turn-${turn.turn_id}`}
                  key={turn.turn_id}
                  onClick={() => setFocusedTurnId(turn.turn_id)}
                >
                  <div className="review-turn-heading">
                    <strong>{turn.turn_id}</strong>
                    <span>{formatTimestamp(turn.start)}–{formatTimestamp(turn.end)}</span>
                    <span className={`review-status-badge ${resolved.verificationStatus.toLowerCase()}`}>
                      {resolved.verificationStatus}
                    </span>
                  </div>
                  <div className="review-turn-speaker">
                    <code>{turn.speaker_id}</code>
                    {resolved.identityVerified
                      ? <span className="review-confirmed-name"><Check size={14} /> {resolved.displayName}</span>
                      : <span className="review-unresolved">No verified participant</span>}
                    {resolved.candidateName && (
                      <span className="review-candidate-name">
                        Unverified candidate: {resolved.candidateName}
                      </span>
                    )}
                  </div>
                  <p className="review-turn-text">{turn.text || "(No transcript text)"}</p>
                  <div className="review-turn-actions">
                    <button
                      type="button"
                      className="review-secondary-button"
                      disabled={!sourceUrl || !sourceConfirmed}
                      onClick={(event) => {
                        event.stopPropagation();
                        void toggleClip(turn);
                      }}
                    >
                      {isActive && isPlaying
                        ? <><Pause size={15} /> Pause</>
                        : <><Play size={15} /> {isActive ? "Resume" : "Play turn"}</>}
                    </button>
                    <button
                      type="button"
                      className="review-secondary-button"
                      disabled={!sourceUrl || !sourceConfirmed}
                      onClick={(event) => {
                        event.stopPropagation();
                        void startClip(turn);
                      }}
                    >
                      <RotateCcw size={15} /> Replay
                    </button>
                    <button
                      type="button"
                      className="review-secondary-button"
                      onClick={(event) => {
                        event.stopPropagation();
                        openEditor("speaker", turn);
                      }}
                    >
                      <UserRound size={15} /> Map speaker
                    </button>
                    <button
                      type="button"
                      className="review-secondary-button"
                      onClick={(event) => {
                        event.stopPropagation();
                        openEditor("turn", turn);
                      }}
                    >
                      Override turn
                    </button>
                    {turnOverride && (
                      <button
                        type="button"
                        className="review-danger-button"
                        onClick={(event) => {
                          event.stopPropagation();
                          requestTurnOverrideRemoval(turn);
                        }}
                      >
                        <Trash2 size={14} /> Remove override
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
            {filteredTurns.length === 0 && (
              <div className="speaker-review-empty">
                No turns match the selected filters.
              </div>
            )}
          </section>

          <aside className="review-editor-column">
            {editor && selectedEditorTurn ? (
              <form className="review-editor" onSubmit={saveMapping}>
                <div className="review-editor-heading">
                  <div>
                    <p className="speaker-review-eyebrow">
                      {editor.kind === "speaker" ? "SPEAKER MAPPING" : "TURN OVERRIDE"}
                    </p>
                    <h2>{editor.kind === "speaker" ? editor.speakerId : editor.turnId}</h2>
                  </div>
                  <button
                    type="button"
                    className="icon-button"
                    onClick={closeEditor}
                    aria-label="Close mapping editor"
                  >
                    <X size={16} />
                  </button>
                </div>
                <p className="review-existing-mapping">
                  Current value: <strong>{mappingDescription(existingMapping)}</strong>
                </p>
                {editor.kind === "speaker" && (
                  <p className="review-inheritance-note">
                    {countInheritedTurns(editor.speakerId, turns, sidecar)} turn(s)
                    would inherit this speaker mapping. Existing turn overrides
                    remain separate and will not be overwritten.
                  </p>
                )}
                <label className="review-field">
                  Verification status
                  <select
                    value={form.status}
                    onChange={(event) => updateForm("status", event.target.value)}
                  >
                    <option value="UNKNOWN">UNKNOWN</option>
                    <option value="UNVERIFIED">UNVERIFIED candidate</option>
                    <option value="VERIFIED">VERIFIED by manual review</option>
                  </select>
                </label>
                {form.status !== "UNKNOWN" && (
                  <>
                    <label className="review-field">
                      Participant name
                      <input
                        type="text"
                        value={form.participantName}
                        onChange={(event) => updateForm("participantName", event.target.value)}
                        maxLength={200}
                        placeholder="Enter the name from the actual meeting roster"
                      />
                    </label>
                    <label className="review-field">
                      Participant ID (if available)
                      <input
                        type="text"
                        value={form.participantId}
                        onChange={(event) => updateForm("participantId", event.target.value)}
                        maxLength={200}
                      />
                    </label>
                  </>
                )}
                {editor.kind === "speaker" && form.status !== "UNKNOWN" && (
                  <fieldset className="review-evidence-list">
                    <legend>Evidence turns for this speaker</legend>
                    {turns
                      .filter((turn) => turn.speaker_id === editor.speakerId)
                      .map((turn) => (
                        <label key={turn.turn_id}>
                          <input
                            type="checkbox"
                            checked={evidenceTurnIds.includes(turn.turn_id)}
                            onChange={() => toggleEvidence(turn.turn_id)}
                          />
                          <span>{turn.turn_id} · {formatTimestamp(turn.start)}</span>
                        </label>
                      ))}
                  </fieldset>
                )}
                <label className="review-field">
                  Reviewer (optional)
                  <input
                    type="text"
                    value={form.reviewer}
                    onChange={(event) => updateForm("reviewer", event.target.value)}
                    maxLength={200}
                  />
                </label>
                {editor.kind === "turn" && (
                  <label className="review-field">
                    Reason for this turn decision
                    <input
                      type="text"
                      value={form.reason}
                      onChange={(event) => updateForm("reason", event.target.value)}
                      maxLength={200}
                      required
                    />
                  </label>
                )}
                {correctionNeedsConfirmation && (
                  <label className="review-correction-confirm">
                    <input
                      type="checkbox"
                      checked={correctionConfirmed}
                      onChange={(event) => setCorrectionConfirmed(event.target.checked)}
                    />
                    I reviewed the existing value and confirm this correction.
                  </label>
                )}
                {form.status !== "UNKNOWN" && !hasParticipant && (
                  <p className="review-field-error">
                    Enter a participant name or ID, or leave this mapping UNKNOWN.
                  </p>
                )}
                <div className="review-editor-actions">
                  <button
                    type="button"
                    className="review-secondary-button"
                    onClick={closeEditor}
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    className="review-primary-button"
                    disabled={!canSaveMapping}
                  >
                    {saving ? "Saving…" : "Save mapping"}
                  </button>
                </div>
              </form>
            ) : (
              <div className="review-editor-empty">
                <UserRound size={23} />
                <strong>Review a speaker or turn</strong>
                <span>
                  Use the turn controls to confirm a speaker-level identity or
                  record an individual turn decision.
                </span>
              </div>
            )}

            <div className="review-roster-note">
              <AlertTriangle size={15} />
              <p>
                No participant-roster API or roster data was found for this
                meeting. Enter a name only after checking the actual Zoho meeting
                roster; OCR candidates are not available as verified choices.
              </p>
            </div>
          </aside>
        </div>
      )}

      {pendingRemoval && (
        <div className="review-dialog-backdrop">
          <form
            className="review-confirm-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="remove-override-title"
            onSubmit={confirmTurnOverrideRemoval}
          >
            <h2 id="remove-override-title">Remove turn override?</h2>
            <p>
              {removableTurn?.turn_id} is currently mapped as{" "}
              <strong>
                {mappingDescription(sidecar.turn_overrides?.[pendingRemoval.turnId])}
              </strong>
              . Removing it may allow the speaker-level mapping to apply.
            </p>
            <label className="review-field">
              Reason
              <input
                value={removalReason}
                onChange={(event) => setRemovalReason(event.target.value)}
                maxLength={200}
                required
              />
            </label>
            <label className="review-correction-confirm">
              <input
                type="checkbox"
                checked={removalConfirmed}
                onChange={(event) => setRemovalConfirmed(event.target.checked)}
              />
              I confirm removal of this turn override.
            </label>
            <div className="review-editor-actions">
              <button
                type="button"
                className="review-secondary-button"
                onClick={() => setPendingRemoval(null)}
              >
                Cancel
              </button>
              <button
                type="submit"
                className="review-danger-button"
                disabled={saving || !removalConfirmed || !removalReason.trim()}
              >
                Remove override
              </button>
            </div>
          </form>
        </div>
      )}

      <footer className="speaker-review-footer">
        <span>
          {focusedTurnId && turnById.has(focusedTurnId)
            ? `Selected ${focusedTurnId}`
            : `${filteredTurns.length} visible turns`}
        </span>
        <button
          type="button"
          className="review-secondary-button"
          onClick={() => setRefreshVersion((value) => value + 1)}
          disabled={loading || saving}
        >
          <RefreshCw size={15} /> Refresh
        </button>
        <button type="button" className="review-secondary-button" onClick={onClose}>
          Back to chat
        </button>
      </footer>
    </section>
  );
}

export default SpeakerReviewView;
