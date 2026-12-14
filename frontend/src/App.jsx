import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { getSpeakerDisplayLabel } from "./speakerLabel.js";
import { removeInlineTranscriptCitations } from "./chatPresentation.js";
import SpeakerReviewView from "./SpeakerReviewView.jsx";
import { API_BASE } from "./speakerReviewApi.js";
import {
  ArrowUpRight,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock3,
  FileText,
  Layers3,
  LoaderCircle,
  Menu,
  MessageSquare,
  Plus,
  Pencil,
  FolderOpen,
  Play,
  Send,
  Sparkles,
  Trash2,
  Upload,
  Video,
  Wifi,
  WifiOff,
  X,
} from "lucide-react";
import "./App.css";

const GLOBAL_MEETINGS_ID = "__all_meetings__";
const CHAT_MEMORY_STORAGE_KEY = "zohomeetingiq.chat-memory.v1";
const CHAT_HISTORY_LIMIT = 8;
const EMPTY_MESSAGES = [];

function createConversation(meetingId = GLOBAL_MEETINGS_ID) {
  return {
    id: crypto.randomUUID(),
    title: "New conversation",
    meetingId,
    messages: [],
    createdAt: Date.now(),
    updatedAt: Date.now(),
  };
}

function createDeepDiveConversation(parentConversation, meetingId, meetingTitle) {
  const now = Date.now();
  return {
    ...parentConversation,
    id: crypto.randomUUID(),
    title: `Deep dive: ${meetingTitle}`,
    meetingId,
    messages: parentConversation.messages.map((message) => ({ ...message })),
    createdAt: now,
    updatedAt: now,
    parentConversationId: parentConversation.id,
  };
}

function getTimestampSeconds(source) {
  if (
    source?.start !== null
    && source?.start !== undefined
    && Number.isFinite(Number(source.start))
  ) {
    return Math.max(0, Number(source.start));
  }

  const parts = String(source?.timestamp || "").split(":").map(Number);
  if (parts.length === 2 || parts.length === 3) {
    if (parts.every(Number.isFinite)) {
      return parts.reduce((seconds, part) => seconds * 60 + part, 0);
    }
  }
  return null;
}

function readChatMemory() {
  try {
    const stored = JSON.parse(localStorage.getItem(CHAT_MEMORY_STORAGE_KEY) || "{}");
    const conversations = Array.isArray(stored.conversations)
      ? stored.conversations.filter((conversation) =>
        conversation
        && typeof conversation.id === "string"
        && Array.isArray(conversation.messages)
      )
      : [];
    if (conversations.length === 0) {
      const conversation = createConversation();
      return {
        conversations: [conversation],
        activeConversationId: conversation.id,
        meetingTitleOverrides: {},
      };
    }

    const activeConversationId = conversations.some(
      (conversation) => conversation.id === stored.activeConversationId,
    )
      ? stored.activeConversationId
      : conversations[0].id;
    return {
      conversations,
      activeConversationId,
      meetingTitleOverrides: (
        stored.meetingTitleOverrides
        && typeof stored.meetingTitleOverrides === "object"
        && !Array.isArray(stored.meetingTitleOverrides)
      ) ? stored.meetingTitleOverrides : {},
    };
  } catch (error) {
    console.warn("Could not read locally saved meeting conversations.", error);
    const conversation = createConversation();
    return {
      conversations: [conversation],
      activeConversationId: conversation.id,
      meetingTitleOverrides: {},
    };
  }
}

function getMeetingStatusLabel(meeting) {
  if (meeting?.status_label) return meeting.status_label;
  switch (meeting?.status) {
    case "completed": return "Ready to chat";
    case "no_audio": return "No usable audio";
    case "no_speech_detected": return "No speech detected";
    case "processing_failed": return "Processing failed";
    default: return "Not processed";
  }
}

function ProcessingProgress({ job }) {
  if (!job) return null;

  const stages = [
    ["diarization", "Diarization"],
    ["clean_transcript", "Clean transcript"],
    ["embeddings", "Vector embeddings"],
  ];

  return (
    <section className={`processing-progress ${job.status === "failed" ? "failed" : ""}`}>
      <div className="processing-progress-heading">
        <div>
          <strong>{job.status === "completed" ? "Video ready" : "Processing your video"}</strong>
          <span>{job.current_stage?.replaceAll("_", " ") || "Queued"}</span>
        </div>
        <b>{job.progress_percent || 0}%</b>
      </div>
      <div
        className="progress-track"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={job.progress_percent || 0}
        aria-label="Video processing progress"
      >
        <span style={{ width: `${job.progress_percent || 0}%` }} />
      </div>
      <div className="processing-stages">
        {stages.map(([id, label]) => {
          const status = job.stages?.[id] || "pending";
          return (
            <div className={`processing-stage ${status}`} key={id}>
              {status === "completed"
                ? <CheckCircle2 size={15} />
                : status === "running"
                  ? <LoaderCircle size={15} className="stage-spinner" />
                  : <span className="stage-pip" />}
              <span>{label}</span>
            </div>
          );
        })}
      </div>
      {job.error && <p className="processing-error">{job.error}</p>}
    </section>
  );
}

function StructuredItems({ title, items, kind }) {
  if (!Array.isArray(items) || items.length === 0) return null;

  return (
    <section className="structured-section">
      <h4>{title}</h4>
      <ul>
        {items.map((item, index) => {
          const label = item.text || item.decision || item.task || item.question || item.deadline;
          const details = kind === "action"
            ? `Assigned to: ${item.assigned_to || "Not specified"} · Deadline: ${item.deadline || "Not specified"} · Status: ${item.status || "Not specified"}`
            : item.description || "";

          return (
            <li key={`${title}-${index}`}>
              <span>{label || "Transcript-supported detail"}</span>
              {details && <small>{details}</small>}
              <small className="structured-citations">
                {item.timestamp || "Timestamp unavailable"}
                {item.speaker_names?.length > 0
                  ? ` · ${item.speaker_names.join(", ")}`
                  : ""}
              </small>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function App() {
  const [initialMemory] = useState(readChatMemory);
  const [conversations, setConversations] = useState(initialMemory.conversations);
  const [activeConversationId, setActiveConversationId] = useState(
    initialMemory.activeConversationId,
  );
  const activeConversation = conversations.find(
    (conversation) => conversation.id === activeConversationId,
  );
  const messages = activeConversation?.messages || EMPTY_MESSAGES;
  const [meetingTitleOverrides, setMeetingTitleOverrides] = useState(
    initialMemory.meetingTitleOverrides,
  );
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);
  const [expandedSources, setExpandedSources] = useState({});
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [conversationsExpanded, setConversationsExpanded] = useState(false);
  const [meetings, setMeetings] = useState([]);
  const [selectedMeetingId, setSelectedMeetingId] = useState(() => (
    initialMemory.conversations.find(
      (conversation) => conversation.id === initialMemory.activeConversationId,
    )?.meetingId || GLOBAL_MEETINGS_ID
  ));
  const [speakerReviewOpen, setSpeakerReviewOpen] = useState(false);
  const [uploadingRecording, setUploadingRecording] = useState(false);
  const [uploadNotice, setUploadNotice] = useState(null);
  const [processingJob, setProcessingJob] = useState(null);
  const [videoMoment, setVideoMoment] = useState(null);
  const [videoPlaybackNotice, setVideoPlaybackNotice] = useState("");

  const chatAreaRef = useRef(null);
  const inputRef = useRef(null);
  const localVideoInputRef = useRef(null);

  useEffect(() => {
    checkBackend();
    loadMeetings();
    const interval = setInterval(() => {
      checkBackend();
      loadMeetings();
    }, 15000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(CHAT_MEMORY_STORAGE_KEY, JSON.stringify({
        conversations,
        activeConversationId,
        meetingTitleOverrides,
      }));
    } catch (error) {
      console.error("Could not save local meeting conversation memory.", error);
    }
  }, [conversations, activeConversationId, meetingTitleOverrides]);

  useEffect(() => {
    const chatArea = chatAreaRef.current;
    if (!chatArea || messages.length === 0) return;

    chatArea.scrollTo({
      top: chatArea.scrollHeight,
      behavior: "smooth",
    });
  }, [messages, loading]);

  async function checkBackend() {
    try {
      const response = await fetch(`${API_BASE}/api/health`);
      setBackendOnline(response.ok);
    } catch {
      setBackendOnline(false);
    }
  }

  async function loadMeetings(preferredMeetingId = null) {
    try {
      const response = await fetch(`${API_BASE}/api/meetings`);
      if (!response.ok) return;

      const data = await response.json();
      const list = data.meetings || [];
      setMeetings(list);

      if (list.length > 0) {
        setSelectedMeetingId((current) => {
            if (preferredMeetingId === GLOBAL_MEETINGS_ID) return GLOBAL_MEETINGS_ID;
          if (current === GLOBAL_MEETINGS_ID) return current;
          if (preferredMeetingId && list.some((meeting) => meeting.id === preferredMeetingId)) {
            return preferredMeetingId;
          }
          if (current && list.some((meeting) => meeting.id === current)) return current;
          return GLOBAL_MEETINGS_ID;
        });
      } else {
        setSelectedMeetingId((current) => current || GLOBAL_MEETINGS_ID);
      }
    } catch {
      setMeetings([]);
      setSelectedMeetingId((current) => current || GLOBAL_MEETINGS_ID);
    }
  }

  async function selectBackendMeeting(meetingId) {
    if (meetingId === GLOBAL_MEETINGS_ID) return;
    const meeting = meetings.find((item) => item.id === meetingId);
    if (!meeting?.chat_available) return;

    try {
      await fetch(`${API_BASE}/api/select-recording`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ recording_id: meetingId }),
      });
    } catch {
      // The chat request also specifies the meeting ID.
    }
  }

  function updateActiveMessages(updateMessages) {
    setConversations((previous) => previous.map((conversation) => {
      if (conversation.id !== activeConversationId) return conversation;
      const nextMessages = typeof updateMessages === "function"
        ? updateMessages(conversation.messages || [])
        : updateMessages;
      const firstQuestion = nextMessages.find((message) => message.role === "user")?.content;
      return {
        ...conversation,
        title: conversation.title === "New conversation" && firstQuestion
          ? `${firstQuestion.slice(0, 48)}${firstQuestion.length > 48 ? "..." : ""}`
          : conversation.title,
        meetingId: selectedMeetingId || GLOBAL_MEETINGS_ID,
        messages: nextMessages,
        updatedAt: Date.now(),
      };
    }));
  }

  function updateActiveConversationScope(meetingId) {
    setSelectedMeetingId(meetingId);
    setConversations((previous) => previous.map((conversation) => (
      conversation.id === activeConversationId
        ? { ...conversation, meetingId, updatedAt: Date.now() }
        : conversation
    )));
  }

  function openConversation(conversation) {
    if (!conversation) return;
    const meetingId = conversation.meetingId || GLOBAL_MEETINGS_ID;
    setActiveConversationId(conversation.id);
    setSelectedMeetingId(meetingId);
    setQuestion("");
    setExpandedSources({});
    selectBackendMeeting(meetingId);
  }

  function openMeetingDeepDive(meetingId) {
    if (!meetingId) return;
    if (
      selectedMeetingId !== GLOBAL_MEETINGS_ID
      || !activeConversation
      || activeConversation.messages.length === 0
    ) {
      selectMeeting(meetingId, { preserveMessages: true });
      return;
    }

    const existingDeepDive = conversations.find((conversation) =>
      conversation.parentConversationId === activeConversation.id
      && conversation.meetingId === meetingId
    );
    if (existingDeepDive) {
      const existingMessageIds = new Set(
        existingDeepDive.messages.map((message) => message.id),
      );
      const newParentMessages = activeConversation.messages
        .filter((message) => !existingMessageIds.has(message.id))
        .map((message) => ({ ...message }));
      const conversationToOpen = newParentMessages.length
        ? {
          ...existingDeepDive,
          messages: [...existingDeepDive.messages, ...newParentMessages],
          updatedAt: activeConversation.updatedAt,
        }
        : existingDeepDive;
      if (newParentMessages.length) {
        setConversations((previous) => previous.map((conversation) => (
          conversation.id === existingDeepDive.id ? conversationToOpen : conversation
        )));
      }
      openConversation(conversationToOpen);
      return;
    }

    const meeting = meetings.find((item) => item.id === meetingId);
    const meetingTitle = meetingTitleOverrides[meetingId]
      || meeting?.title
      || `Meeting ${meetingId.slice(-6)}`;
    const conversation = createDeepDiveConversation(
      activeConversation,
      meetingId,
      meetingTitle,
    );
    setConversations((previous) => [conversation, ...previous]);
    setActiveConversationId(conversation.id);
    setSelectedMeetingId(meetingId);
    setQuestion("");
    setExpandedSources({});
    selectBackendMeeting(meetingId);
  }

  function selectMeeting(meetingId, { preserveMessages = false } = {}) {
    if (!meetingId) return;

    if (preserveMessages) {
      updateActiveConversationScope(meetingId);
      setQuestion("");
      setExpandedSources({});
      selectBackendMeeting(meetingId);
      return;
    }

    if (meetingId === selectedMeetingId) return;

    if (messages.length === 0) {
      updateActiveConversationScope(meetingId);
      setQuestion("");
      setExpandedSources({});
      selectBackendMeeting(meetingId);
      return;
    }

    const existingConversation = conversations
      .filter((conversation) =>
        conversation.id !== activeConversationId
        && (conversation.meetingId || GLOBAL_MEETINGS_ID) === meetingId
      )
      .sort((left, right) => right.updatedAt - left.updatedAt)[0];
    if (existingConversation) {
      openConversation(existingConversation);
      return;
    }

    const conversation = createConversation(meetingId);
    setConversations((previous) => [conversation, ...previous]);
    setActiveConversationId(conversation.id);
    setSelectedMeetingId(meetingId);
    setQuestion("");
    setExpandedSources({});
    selectBackendMeeting(meetingId);
  }

  async function processLocalVideo(file = null) {
    if (uploadingRecording || !backendOnline) return;

    const formData = new FormData();
    if (file) formData.append("video", file, file.name);
    if (
      selectedMeetingId
      && selectedMeetingId !== GLOBAL_MEETINGS_ID
      && !selectedMeetingId.startsWith("local_")
    ) {
      formData.append("fallback_recording_id", selectedMeetingId);
    }

    setUploadingRecording(true);
    setUploadNotice({
      kind: "info",
      message: file ? "Uploading and validating the local MP4..." : "Checking the configured local video path...",
    });

    try {
      const response = await fetch(`${API_BASE}/api/local-recordings`, {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to start recording processing.");
      }

      if (!data.job_id) {
        throw new Error("The backend did not return a processing job ID.");
      }

      setUploadNotice({
        kind: "info",
        message: data.fallback_used
          ? "The local video was invalid. Processing the selected Zoho recording instead..."
          : "Processing the recording. Transcription and embedding generation may take several minutes...",
      });
      setProcessingJob({
        status: "queued",
        progress_percent: 0,
        current_stage: "queued",
        stages: {
          diarization: "pending",
          clean_transcript: "pending",
          embeddings: "pending",
        },
      });

      while (true) {
        await new Promise((resolve) => setTimeout(resolve, 2000));
        const statusResponse = await fetch(
          `${API_BASE}/api/local-recordings/jobs/${data.job_id}`,
        );
        const statusData = await statusResponse.json();

        if (!statusResponse.ok) {
          throw new Error(statusData.detail || "Unable to read processing status.");
        }

        const job = statusData.job;
        setProcessingJob(job);
        if (job.status === "failed") {
          throw new Error(job.error || "Recording processing failed.");
        }

        if (job.status === "completed") {
          const result = job.result || {};
          await loadMeetings(GLOBAL_MEETINGS_ID);
          setUploadNotice({
            kind: "success",
            message: job.fallback_used
              ? `Processed the selected Zoho recording: ${result.title || result.recording_id}.`
              : `Local recording ready to chat: ${result.title || result.recording_id}.`,
          });
          return;
        }
      }
    } catch (error) {
      setUploadNotice({
        kind: "error",
        message: error.message || "Recording processing failed.",
      });
    } finally {
      setUploadingRecording(false);
      if (localVideoInputRef.current) {
        localVideoInputRef.current.value = "";
      }
    }
  }

  async function sendMessage(event) {
    event?.preventDefault();

    const currentQuestion = question.trim();

    if (!currentQuestion || loading || !selectedMeetingId || !selectedMeetingReady) return;

    const userMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: currentQuestion,
    };

    const previousHistory = messages
      .filter((message) => !message.error)
      .slice(-CHAT_HISTORY_LIMIT)
      .map((message) => ({
        role: message.role,
        content: message.role === "assistant"
          ? removeInlineTranscriptCitations(message.content)
          : message.content,
      }));

    updateActiveMessages((previous) => [...previous, userMessage]);
    setQuestion("");
    setLoading(true);
    setExpandedSources({});

    try {
      const response = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question: currentQuestion,
          history: previousHistory,
          recording_id: isGlobalChat ? null : selectedMeetingId,
          scope: isGlobalChat ? "global" : "meeting",
          meeting_title_overrides: meetingTitleOverrides,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to generate an answer.");
      }

      const assistantSources = data.sources ?? data.evidence ?? [];
      const assistantMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: data.answer || "No answer was generated.",
        sources: assistantSources,
        passages: data.retrieved_passages || [],
        meetingSummary: data.meeting_summary && typeof data.meeting_summary === "object"
          ? data.meeting_summary
          : null,
        decisions: Array.isArray(data.decisions) ? data.decisions : [],
        actionItems: Array.isArray(data.action_items) ? data.action_items : [],
        matchedMeetings: Array.isArray(data.matched_meetings) ? data.matched_meetings : [],
      };

      updateActiveMessages((previous) => [...previous, assistantMessage]);
      setBackendOnline(true);
    } catch (error) {
      updateActiveMessages((previous) => [
        ...previous,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: `I couldn't connect to the meeting assistant. ${error.message}`,
          sources: [],
          error: true,
        },
      ]);

      checkBackend();
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  }

  function startNewChat() {
    const conversation = createConversation(GLOBAL_MEETINGS_ID);
    setConversations((previous) => [conversation, ...previous]);
    setActiveConversationId(conversation.id);
    setSelectedMeetingId(GLOBAL_MEETINGS_ID);
    setQuestion("");
    setExpandedSources({});
    inputRef.current?.focus();
  }

  function deleteConversation(conversationId) {
    const conversation = conversations.find((item) => item.id === conversationId);
    if (!conversation) return;
    if (!window.confirm(`Delete "${conversation.title}" from local chat history?`)) return;

    const remaining = conversations.filter((item) => item.id !== conversationId);
    if (conversationId !== activeConversationId) {
      setConversations(remaining);
      return;
    }

    const nextConversation = remaining[0] || createConversation();
    setConversations(remaining.length > 0 ? remaining : [nextConversation]);
    setActiveConversationId(nextConversation.id);
    setSelectedMeetingId(nextConversation.meetingId || GLOBAL_MEETINGS_ID);
    setQuestion("");
    setExpandedSources({});
  }

  function renameMeeting(meeting) {
    const currentTitle = meetingTitleOverrides[meeting.id] || meeting.title;
    const enteredTitle = window.prompt("Meeting name for this browser only:", currentTitle);
    if (enteredTitle === null) return;
    const title = enteredTitle.trim();
    setMeetingTitleOverrides((previous) => {
      const updated = { ...previous };
      if (!title || title === meeting.title) {
        delete updated[meeting.id];
      } else {
        updated[meeting.id] = title.slice(0, 120);
      }
      return updated;
    });
  }

  function toggleSource(messageId, sourceIndex) {
    const key = `${messageId}-${sourceIndex}`;

    setExpandedSources((previous) => ({
      ...previous,
      [key]: !previous[key],
    }));
  }

  function openSourceMoment(source) {
    const meetingId = source.meeting_id
      || (selectedMeetingId !== GLOBAL_MEETINGS_ID ? selectedMeetingId : null);
    const seconds = getTimestampSeconds(source);
    if (!meetingId || seconds === null) return;

    const meeting = meetings.find((item) => item.id === meetingId);
    const title = meetingTitleOverrides[meetingId]
      || meeting?.title
      || source.meeting_title
      || "Meeting";
    setVideoPlaybackNotice("");
    setVideoMoment({
      meetingId,
      title,
      timestamp: source.timestamp || "00:00:00",
      seconds,
    });
    openMeetingDeepDive(meetingId);
  }

  useEffect(() => {
    if (!videoMoment) return undefined;
    function closeOnEscape(event) {
      if (event.key === "Escape") setVideoMoment(null);
    }
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [videoMoment]);

  const isGlobalChat = selectedMeetingId === GLOBAL_MEETINGS_ID;
  const selectedMeeting = isGlobalChat
    ? null
    : meetings.find((meeting) => meeting.id === selectedMeetingId) || meetings[0] || null;
  const selectedMeetingReady = isGlobalChat
    ? meetings.some((meeting) => meeting.chat_available)
    : !!selectedMeeting?.chat_available;
  const selectedMeetingStatus = isGlobalChat
    ? `${meetings.filter((meeting) => meeting.chat_available).length} processed videos searchable`
    : getMeetingStatusLabel(selectedMeeting);
  const parentConversation = activeConversation?.parentConversationId
    ? conversations.find(
      (conversation) => conversation.id === activeConversation.parentConversationId,
    )
    : null;

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "" : "sidebar-hidden"}`}>
        <div className="brand">
          <div className="brand-text">
            <h2>Meeting<span>IQ</span></h2>
          </div>
          <button
            className="icon-button sidebar-close"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close sidebar"
          >
            <X size={19} />
          </button>
        </div>

        <button className="new-chat-button" onClick={startNewChat}>
          <Plus size={19} />
          <span>New conversation</span>
        </button>

        <div className="sidebar-section conversation-section">
          <div className="section-heading">
            <button
              type="button"
              className="section-toggle"
              onClick={() => setConversationsExpanded((expanded) => !expanded)}
              aria-expanded={conversationsExpanded}
            >
              {conversationsExpanded
                ? <ChevronDown size={14} />
                : <ChevronRight size={14} />}
              <span className="section-label">CONVERSATIONS</span>
              <small>{conversations.length}</small>
            </button>
          </div>
          {conversationsExpanded && (
            <div className="conversation-list">
              {[...conversations]
                .sort((left, right) => right.updatedAt - left.updatedAt)
                .map((conversation) => {
                  const conversationMeetingId = conversation.meetingId || GLOBAL_MEETINGS_ID;
                  const meeting = meetings.find((item) => item.id === conversationMeetingId);
                  const scopeLabel = conversationMeetingId === GLOBAL_MEETINGS_ID
                    ? "All meetings"
                    : meetingTitleOverrides[conversationMeetingId]
                      || meeting?.title
                      || `Meeting ${conversationMeetingId.slice(-6)}`;
                  return (
                    <div className="conversation-row" key={conversation.id}>
                      <button
                        type="button"
                        className={`conversation-item ${activeConversationId === conversation.id ? "active" : ""}`}
                        onClick={() => openConversation(conversation)}
                        title={conversation.title}
                      >
                        <MessageSquare size={15} />
                        <span>
                          <strong>{conversation.title}</strong>
                          <small>{scopeLabel}</small>
                        </span>
                      </button>
                      <button
                        type="button"
                        className="conversation-delete"
                        onClick={() => deleteConversation(conversation.id)}
                        aria-label={`Delete ${conversation.title}`}
                        title="Delete conversation"
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  );
                })}
            </div>
          )}
        </div>

        <div className="sidebar-section video-section">
          <div className="section-heading">
            <span className="section-label">VIDEOS</span>
            <button
              className="section-upload"
              type="button"
              onClick={() => localVideoInputRef.current?.click()}
              disabled={!backendOnline || uploadingRecording}
              title="Upload a meeting video"
            >
              <Upload size={13} />
              Upload
            </button>
          </div>

          <div className="video-list-scroll">
            <button
              type="button"
              className={`workspace-card global-workspace-card ${isGlobalChat ? "selected" : ""}`}
              onClick={() => selectMeeting(GLOBAL_MEETINGS_ID)}
            >
              <div className="workspace-icon global-workspace-icon">
                <Layers3 size={19} />
              </div>
              <div className="workspace-info">
                <strong>All meetings</strong>
                <span>{meetings.filter((meeting) => meeting.chat_available).length} ready to search together</span>
              </div>
              <span className={`meeting-dot ${meetings.some((meeting) => meeting.chat_available) ? "meeting-ready" : "meeting-not-ready"}`} />
            </button>

            {meetings.length > 0 ? (
              meetings.map((meeting) => (
                <div className="workspace-list-row" key={meeting.id}>
                  <button
                    type="button"
                    className={`workspace-card ${selectedMeetingId === meeting.id ? "selected" : ""}`}
                    onClick={() => selectMeeting(meeting.id)}
                  >
                    <div className="workspace-icon">
                      <Video size={19} />
                    </div>
                    <div className="workspace-info">
                      <strong>
                        {meetingTitleOverrides[meeting.id]
                          || meeting.title
                          || `Meeting ${meeting.id.slice(-4)}`}
                      </strong>
                      <span>{getMeetingStatusLabel(meeting)}</span>
                    </div>
                    <span className={`meeting-dot ${meeting.chat_available ? "meeting-ready" : "meeting-not-ready"}`} />
                  </button>
                  <button
                    type="button"
                    className="meeting-rename-button"
                    onClick={() => renameMeeting(meeting)}
                    aria-label={`Rename ${meeting.title}`}
                    title="Rename for this browser only"
                  >
                    <Pencil size={14} />
                  </button>
                </div>
              ))
            ) : (
              <div className="workspace-card empty">
                <div className="workspace-icon">
                  <Video size={19} />
                </div>
                <div className="workspace-info">
                  <strong>No meetings loaded</strong>
                  <span>Process a recording first</span>
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="sidebar-bottom">
          <div className="model-card">
            <div className="model-icon">
              <Sparkles size={17} />
            </div>
            <div>
              <strong>Qwen 2.5 · 3B</strong>
              <span>Local language model</span>
            </div>
          </div>

          <div className={`connection-status ${backendOnline ? "connected" : "disconnected"}`}>
            {backendOnline ? <Wifi size={15} /> : <WifiOff size={15} />}
            <span>{backendOnline ? "Backend connected" : "Backend offline"}</span>
          </div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="topbar-left">
            {!sidebarOpen && (
              <button
                className="icon-button"
                onClick={() => setSidebarOpen(true)}
                aria-label="Open sidebar"
              >
                <Menu size={21} />
              </button>
            )}

            <div className={`mobile-brand ${sidebarOpen ? "mobile-brand-hidden" : ""}`}>
              <strong>Meeting<span>IQ</span></strong>
            </div>

            <div className="meeting-label">
              <span className="meeting-indicator" />
              {isGlobalChat
                ? "All meetings"
                : selectedMeeting
                  ? meetingTitleOverrides[selectedMeeting.id] || selectedMeeting.title
                  : "No active meeting"}
            </div>
            {parentConversation && (
              <button
                type="button"
                className="deep-dive-return-button"
                onClick={() => openConversation(parentConversation)}
                title="Return to the original global conversation"
              >
                <Layers3 size={14} />
                Back to global chat
              </button>
            )}
          </div>

          <div className="topbar-right">
            <input
              ref={localVideoInputRef}
              type="file"
              accept=".mp4,video/mp4"
              className="visually-hidden"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) processLocalVideo(file);
              }}
            />
            <button
              className="icon-button local-video-button"
              type="button"
              disabled={!backendOnline || uploadingRecording}
              onClick={() => localVideoInputRef.current?.click()}
              title="Upload a local MP4"
              aria-label="Upload a local MP4"
            >
              <Upload size={18} />
            </button>
            <button
              className="icon-button local-video-button"
              type="button"
              disabled={!backendOnline || uploadingRecording}
              onClick={() => processLocalVideo()}
              title="Process ZOHOMEETINGIQ_LOCAL_VIDEO_PATH from the backend environment"
              aria-label="Process configured local test video"
            >
              <FolderOpen size={18} />
            </button>
            <span className={`status-label ${backendOnline ? "status-online" : "status-offline"}`}>
              <span />
              {backendOnline ? "System online" : "System offline"}
            </span>

            <button
              className="icon-button"
              onClick={() => deleteConversation(activeConversationId)}
              title="Delete conversation"
              aria-label="Delete conversation"
            >
              <Trash2 size={18} />
            </button>
            <button
              className={`review-mode-toggle ${speakerReviewOpen ? "active" : ""}`}
              type="button"
              disabled={!selectedMeeting || isGlobalChat || selectedMeeting.record_type === "hybrid"}
              onClick={() => setSpeakerReviewOpen((open) => !open)}
            >
              <FileText size={16} />
              {speakerReviewOpen ? "Close review" : "Speaker review"}
            </button>
          </div>
        </header>

        {speakerReviewOpen ? (
          <SpeakerReviewView
            key={selectedMeetingId || "no-meeting"}
            meeting={selectedMeeting}
            onClose={() => setSpeakerReviewOpen(false)}
          />
        ) : (
          <>
        <section
          className={`chat-area ${messages.length === 0 ? "chat-area-empty" : ""}`}
          ref={chatAreaRef}
          aria-live="polite"
        >
          {uploadNotice && (
            <div
              className={`local-upload-notice ${uploadNotice.kind}`}
              role={uploadNotice.kind === "error" ? "alert" : "status"}
            >
              {uploadNotice.message}
            </div>
          )}
          {processingJob && (uploadingRecording || processingJob.status === "failed") && (
            <ProcessingProgress job={processingJob} />
          )}
          {messages.length === 0 ? (
            <div className="welcome-screen">
              <div className="welcome-wave-scene" aria-hidden="true">
                <span className="welcome-wave-band" />
                <span className="welcome-wave-band" />
                <span className="welcome-wave-band" />
              </div>

              <div className="welcome-eyebrow">
                <span /> {isGlobalChat ? "YOUR MEETING MEMORY" : "YOUR AI MEETING ASSISTANT"}
              </div>

              <h1 className="welcome-title">
                Your meetings.
                <br />
                <span>Understood.</span>
              </h1>

              <p className="welcome-description">
                {isGlobalChat
                  ? "Ask across every processed video. Find which meeting covered a topic, then open it to continue with focused questions."
                  : "Ask questions about your recorded meeting. Find important discussions, decisions and details with precise timestamps."}
              </p>

              {isGlobalChat && (
                <div className={`meeting-status-card ${selectedMeetingReady ? "meeting-status-success" : "meeting-status-warning"}`}>
                  <div className={`meeting-status-indicator ${selectedMeetingReady ? "meeting-ready" : "meeting-not-ready"}`} />
                  <div>
                    <strong>{selectedMeetingStatus}</strong>
                    <p>Global chat searches the transcript embeddings across all ready videos and points you to the matching meeting.</p>
                  </div>
                </div>
              )}

              {selectedMeeting && (
                <div className={`meeting-status-card ${selectedMeetingReady ? "meeting-status-success" : "meeting-status-warning"}`}>
                  <div className={`meeting-status-indicator ${selectedMeetingReady ? "meeting-ready" : "meeting-not-ready"}`} />
                  <div>
                    <strong>{selectedMeetingStatus}</strong>
                    <p>{selectedMeetingReady
                      ? "This recording is processed, diarized and indexed. You can ask questions about its transcript."
                      : (selectedMeeting.reason || "This recording is not ready for chat. Select a processed recording to ask questions.")}</p>
                  </div>
                </div>
              )}

              {selectedMeetingReady && (
              <div className="suggestion-grid">
                {[
                  {
                    icon: <FileText size={19} />,
                    title: "Meeting summary",
                    description: "What were the main topics discussed?",
                  },
                  {
                    icon: <Clock3 size={19} />,
                    title: "Important moments",
                    description: "Show me the important discussion timestamps.",
                  },
                  {
                    icon: <MessageSquare size={19} />,
                    title: "Key decisions",
                    description: "What decisions were made during the meeting?",
                  },
                  {
                    icon: <Sparkles size={19} />,
                    title: "Action items",
                    description: "What follow-up actions were discussed?",
                  },
                ].map((item) => (
                  <button
                    className="suggestion-card"
                    key={item.title}
                    onClick={() => {
                      setQuestion(item.description);
                      inputRef.current?.focus();
                    }}
                  >
                    <div className="suggestion-icon">{item.icon}</div>
                    <strong>{item.title}</strong>
                    <span>{item.description}</span>
                  </button>
                ))}
              </div>
              )}
            </div>
          ) : (
            <div className="messages-container">
              {messages.map((message) => (
                <article
                  className={`message-row ${message.role === "user" ? "user-row" : "assistant-row"}`}
                  key={message.id}
                >
                  {message.role === "assistant" && (
                    <div className="assistant-avatar">
                      <Bot size={19} />
                    </div>
                  )}

                  <div className="message-content">
                    <div className="message-author">
                      {message.role === "user" ? "You" : "MeetingIQ"}
                      {message.role === "assistant" && !message.error && (
                        <span className="ai-label">AI GENERATED</span>
                      )}
                    </div>

                    <div className={`message-bubble ${message.error ? "error-bubble" : ""}`}>
                      {message.role === "assistant" ? (
                        <ReactMarkdown>
                          {removeInlineTranscriptCitations(message.content)}
                        </ReactMarkdown>
                      ) : (
                        <p>{message.content}</p>
                      )}
                    </div>

                    {(message.meetingSummary || message.decisions?.length > 0 || message.actionItems?.length > 0) && (
                      <div className="structured-results">
                        {message.meetingSummary && (
                          <>
                            <h3>Full-meeting summary</h3>
                            {message.meetingSummary.meeting_overview && (
                              <p className="summary-overview">{message.meetingSummary.meeting_overview}</p>
                            )}
                            <StructuredItems title="Main topics" items={message.meetingSummary.main_topics} />
                            <StructuredItems title="Important points" items={message.meetingSummary.important_points} />
                            <StructuredItems title="Decisions" items={message.meetingSummary.decisions} />
                            <StructuredItems title="Problems and concerns" items={message.meetingSummary.problems_and_concerns} />
                            <StructuredItems title="Action items" items={message.meetingSummary.action_items} kind="action" />
                            <StructuredItems title="Deadlines" items={message.meetingSummary.deadlines} />
                            <StructuredItems title="Unresolved questions" items={message.meetingSummary.unresolved_questions} />
                          </>
                        )}
                        {!message.meetingSummary && (
                          <>
                            <StructuredItems title="Decisions" items={message.decisions} />
                            <StructuredItems title="Action items" items={message.actionItems} kind="action" />
                          </>
                        )}
                      </div>
                    )}

                    {message.role === "assistant" && message.sources?.length > 0 && (
                      <>
                      {message.matchedMeetings?.length > 0 && (
                        <div className="matched-meetings">
                          <div className="sources-heading">
                            <Layers3 size={16} />
                            <strong>Meetings that match</strong>
                          </div>
                          <div className="matched-meeting-list">
                            {message.matchedMeetings.map((meeting) => (
                              <button
                                type="button"
                                className="matched-meeting-card"
                                key={meeting.id}
                                onClick={() => openMeetingDeepDive(meeting.id)}
                              >
                                <span className="matched-meeting-icon"><Video size={16} /></span>
                                <span><strong>{meeting.title}</strong><small>{meeting.passage_count} relevant moments</small></span>
                                <ArrowUpRight size={16} />
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                      <div className="sources-panel">
                        <div className="sources-heading">
                          <Clock3 size={16} />
                          <strong>Relevant transcript moments</strong>
                          <span>{message.sources.length} references</span>
                        </div>

                        <div className="source-list">
                          {message.sources.map((source, index) => {
                            const sourceKey = `${message.id}-${index}`;
                            const expanded = !!expandedSources[sourceKey];
                            const identityLabel = getSpeakerDisplayLabel(source);
                            const sourceSeconds = getTimestampSeconds(source);

                            return (
                              <div className="source-item" key={sourceKey}>
                                <button
                                  className="source-toggle"
                                  onClick={() => toggleSource(message.id, index)}
                                >
                                  <span className="timestamp-chip">
                                    {source.timestamp || "Timestamp unavailable"}
                                  </span>
                                  {source.meeting_title && (
                                    <span className="source-meeting-title">{source.meeting_title}</span>
                                  )}
                                  <span className="source-identity">
                                    {identityLabel}
                                  </span>
                                  <span className="source-preview">
                                    {source.text}
                                  </span>
                                  <span className="source-expand">
                                    {expanded ? "−" : "+"}
                                  </span>
                                </button>

                                {expanded && (
                                  <div className="source-expanded">
                                    {source.text}
                                  </div>
                                )}
                                {source.meeting_id && sourceSeconds !== null && (
                                  <button
                                    className="source-meeting-link"
                                    type="button"
                                    onClick={() => openSourceMoment(source)}
                                  >
                                    Play from this moment <Play size={13} />
                                  </button>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      </div>
                      </>
                    )}
                  </div>
                </article>
              ))}

              {loading && (
                <div className="message-row assistant-row">
                  <div className="assistant-avatar">
                    <Bot size={19} />
                  </div>
                  <div className="message-content">
                    <div className="message-author">MeetingIQ</div>
                    <div className="typing-bubble">
                      <span />
                      <span />
                      <span />
                      <small>Working on your answer. A full-meeting summary may take a little longer.</small>
                    </div>
                  </div>
                </div>
              )}

            </div>
          )}
        </section>

        <footer className="composer-area">
          <form className="composer" onSubmit={sendMessage}>
            <textarea
              ref={inputRef}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  sendMessage();
                }
              }}
              placeholder={loading
                ? "MeetingIQ is preparing your answer..."
                : selectedMeetingReady
                  ? isGlobalChat
                    ? "Ask across all processed meetings..."
                    : `Ask anything about ${selectedMeeting.title}...`
                  : "Select a processed meeting to start chatting..."}
              rows={1}
              disabled={loading || !selectedMeetingId || !selectedMeetingReady}
            />

            <button
              className="send-button"
              type="submit"
              disabled={!question.trim() || loading || !selectedMeetingId || !selectedMeetingReady}
              aria-label="Send message"
            >
              <Send size={19} />
            </button>
          </form>

          <div className="composer-caption">
            <span><Sparkles size={13} /> Powered by local AI</span>
            <span>Meeting transcript grounded answers</span>
          </div>
        </footer>
          </>
        )}
      </main>
      {videoMoment && (
        <div
          className="video-moment-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setVideoMoment(null);
          }}
        >
          <section
            className="video-moment-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="video-moment-title"
          >
            <header className="video-moment-header">
              <div>
                <h2 id="video-moment-title">{videoMoment.title}</h2>
                <span>Playing from {videoMoment.timestamp}</span>
              </div>
              <button
                className="icon-button"
                type="button"
                onClick={() => setVideoMoment(null)}
                aria-label="Close video"
                title="Close video"
              >
                <X size={18} />
              </button>
            </header>
            <video
              key={videoMoment.meetingId}
              className="video-moment-player"
              src={`${API_BASE}/api/meetings/${encodeURIComponent(videoMoment.meetingId)}/video`}
              controls
              autoPlay
              playsInline
              preload="metadata"
              onLoadedMetadata={(event) => {
                const player = event.currentTarget;
                if (
                  Number.isFinite(player.duration)
                  && videoMoment.seconds >= player.duration
                ) {
                  setVideoPlaybackNotice(
                    "This transcript timestamp is beyond the available video duration.",
                  );
                  return;
                }
                player.currentTime = videoMoment.seconds;
                player.play().then(
                  () => setVideoPlaybackNotice(""),
                  () => setVideoPlaybackNotice(
                    "The video is positioned at this moment. Press Play to start.",
                  ),
                );
              }}
              onError={() => setVideoPlaybackNotice(
                "The original video is unavailable for this meeting.",
              )}
            />
            {videoPlaybackNotice && (
              <p className="video-moment-notice" role="status">
                {videoPlaybackNotice}
              </p>
            )}
          </section>
        </div>
      )}
    </div>
  );
}

export default App;
