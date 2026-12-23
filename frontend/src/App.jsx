import { useCallback, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { useAuth } from "./useAuth.js";
import {
  removeInlineTranscriptCitations,
  removeInlineTranscriptSpeakerLabels,
} from "./chatPresentation.js";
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
  LogOut,
  Menu,
  MessageSquare,
  Plus,
  Pencil,
  FolderOpen,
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

function getTimestampLabel(source) {
  const timestamp = String(source?.timestamp || "").trim();
  const normalizedTimestamp = timestamp.toLowerCase();
  if (
    timestamp
    && normalizedTimestamp !== "time unknown"
    && normalizedTimestamp !== "timestamp unavailable"
  ) {
    return timestamp;
  }

  const seconds = getTimestampSeconds(source);
  if (seconds === null) return null;
  const totalSeconds = Math.floor(seconds);
  return [
    Math.floor(totalSeconds / 3600),
    Math.floor((totalSeconds % 3600) / 60),
    totalSeconds % 60,
  ].map((part) => String(part).padStart(2, "0")).join(":");
}

function readChatMemory() {
  const conversation = createConversation();
  return {
    conversations: [conversation],
    activeConversationId: conversation.id,
    meetingTitleOverrides: {},
  };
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

function isGlobalChatAvailable(meeting) {
  return meeting?.global_chat_available ?? meeting?.chat_available ?? false;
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
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function App() {
  const {
    getAccessTokenSilently,
    isAuthenticated,
    isLoading: authLoading,
    login,
    logout,
    user,
    isLocalDevelopment = false,
  } = useAuth();
  const sessionSubject = isAuthenticated ? user?.sub : null;
  const authenticatedFetch = useCallback(async (input, init = {}) => {
    const token = await getAccessTokenSilently();
    const headers = new Headers(init.headers || {});
    headers.set("Authorization", `Bearer ${token}`);
    const response = await fetch(input, { ...init, headers });
    if (response.status === 401 && !isLocalDevelopment) logout();
    return response;
  }, [getAccessTokenSilently, isLocalDevelopment, logout]);
  const [loginUsername, setLoginUsername] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [loginError, setLoginError] = useState("");
  const [loginPending, setLoginPending] = useState(false);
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
  const [uploadingRecording, setUploadingRecording] = useState(false);
  const [uploadNotice, setUploadNotice] = useState(null);
  const [processingJob, setProcessingJob] = useState(null);
  const [conversationOwner, setConversationOwner] = useState(null);

  const chatAreaRef = useRef(null);
  const inputRef = useRef(null);
  const localVideoInputRef = useRef(null);
  const conversationReadyRef = useRef(false);

  const checkBackend = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/health`);
      setBackendOnline(response.ok);
    } catch {
      setBackendOnline(false);
    }
  }, []);

  const loadMeetings = useCallback(async (preferredMeetingId = null) => {
    if (!isAuthenticated) return;
    try {
      const response = await authenticatedFetch(`${API_BASE}/api/meetings`);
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
  }, [authenticatedFetch, isAuthenticated]);

  const refreshActiveProcessingJob = useCallback(async () => {
    const response = await authenticatedFetch(
      `${API_BASE}/api/local-recordings/jobs`,
    );
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Unable to load processing status.");
    }
    return data.job || null;
  }, [authenticatedFetch]);

  useEffect(() => {
    if (!isAuthenticated) return undefined;
    const initialLoad = setTimeout(() => {
      checkBackend();
      loadMeetings();
    }, 0);
    const interval = setInterval(() => {
      checkBackend();
      loadMeetings();
    }, 15000);
    return () => {
      clearTimeout(initialLoad);
      clearInterval(interval);
    };
  }, [isAuthenticated, checkBackend, loadMeetings]);

  useEffect(() => {
    if (!isAuthenticated) {
      conversationReadyRef.current = false;
      return undefined;
    }
    conversationReadyRef.current = false;
    let cancelled = false;
    async function loadConversationState() {
      try {
        const response = await authenticatedFetch(`${API_BASE}/api/conversations`);
        if (!response.ok) {
          throw new Error("Could not load conversation state.");
        }
        const state = await response.json();
        if (cancelled) return;
        if (Array.isArray(state.conversations) && state.conversations.length > 0) {
          setConversations(state.conversations);
          setActiveConversationId(
            state.activeConversationId
              || state.conversations[0].id,
          );
        }
        if (
          state.meetingTitleOverrides
          && typeof state.meetingTitleOverrides === "object"
        ) {
          setMeetingTitleOverrides(state.meetingTitleOverrides);
        }
        conversationReadyRef.current = true;
        setConversationOwner(sessionSubject);
      } catch (error) {
        console.error("Could not load database conversation state.", error);
      }
    }
    loadConversationState();
    return () => {
      cancelled = true;
    };
  }, [isAuthenticated, authenticatedFetch, sessionSubject]);

  useEffect(() => {
    if (!isAuthenticated) return undefined;
    let cancelled = false;
    refreshActiveProcessingJob()
      .then((job) => {
        if (!cancelled && job) setProcessingJob(job);
      })
      .catch((error) => {
        console.error("Could not resume a queued recording job.", error);
      });
    return () => {
      cancelled = true;
    };
  }, [isAuthenticated, refreshActiveProcessingJob]);

  useEffect(() => {
    if (
      !isAuthenticated
      || !sessionSubject
      || !conversationReadyRef.current
      || conversationOwner !== sessionSubject
    ) {
      return undefined;
    }
    let cancelled = false;
    async function saveConversationState() {
      try {
        await authenticatedFetch(`${API_BASE}/api/conversations`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            conversations,
            activeConversationId,
            meetingTitleOverrides,
          }),
        });
      } catch (error) {
        if (!cancelled) {
          console.error("Could not save database conversation state.", error);
        }
      }
    }
    saveConversationState();
    return () => {
      cancelled = true;
    };
  }, [
    isAuthenticated,
    sessionSubject,
    conversationOwner,
    authenticatedFetch,
    conversations,
    activeConversationId,
    meetingTitleOverrides,
  ]);

  useEffect(() => {
    if (
      !isAuthenticated
      || !processingJob?.job_id
      || ["completed", "failed"].includes(processingJob.status)
    ) {
      return undefined;
    }
    let cancelled = false;
    async function pollJob() {
      try {
        const response = await authenticatedFetch(
          `${API_BASE}/api/local-recordings/jobs/${processingJob.job_id}`,
        );
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.detail || "Unable to read processing status.");
        }
        if (cancelled) return;
        const job = data.job;
        setProcessingJob(job);
        if (job.status === "failed") {
          setUploadNotice({
            kind: "error",
            message: job.error || "Recording processing failed.",
          });
        } else if (job.status === "completed") {
          const result = job.result || {};
          await loadMeetings(GLOBAL_MEETINGS_ID);
          setUploadNotice({
            kind: "success",
            message: job.fallback_used
              ? `Processed the selected Zoho recording: ${result.title || result.recording_id}.`
              : `Recording ready to chat: ${result.title || result.recording_id}.`,
          });
        }
      } catch (error) {
        if (!cancelled) {
          console.error("Could not refresh recording-job status.", error);
        }
      }
    }
    pollJob();
    const interval = setInterval(pollJob, 2000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [
    isAuthenticated,
    processingJob?.job_id,
    processingJob?.status,
    authenticatedFetch,
    loadMeetings,
  ]);

  useEffect(() => {
    if (
      !isAuthenticated
      || !processingJob?.job_id
      || !["completed", "failed"].includes(processingJob.status)
    ) {
      return undefined;
    }
    let cancelled = false;
    refreshActiveProcessingJob()
      .then((job) => {
        if (!cancelled && job && job.job_id !== processingJob.job_id) {
          setProcessingJob(job);
        }
      })
      .catch((error) => {
        console.error("Could not load the next queued recording job.", error);
      });
    return () => {
      cancelled = true;
    };
  }, [
    isAuthenticated,
    processingJob?.job_id,
    processingJob?.status,
    refreshActiveProcessingJob,
  ]);

  useEffect(() => {
    const chatArea = chatAreaRef.current;
    if (!chatArea || messages.length === 0) return;

    chatArea.scrollTo({
      top: chatArea.scrollHeight,
      behavior: "smooth",
    });
  }, [messages, loading]);

  async function selectBackendMeeting(meetingId) {
    if (meetingId === GLOBAL_MEETINGS_ID) return;
    const meeting = meetings.find((item) => item.id === meetingId);
    if (!meeting?.chat_available) return;

    try {
      await authenticatedFetch(`${API_BASE}/api/select-recording`, {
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
        ? {
          ...conversation,
          meetingId,
          deepDiveMeetingId: null,
          updatedAt: Date.now(),
        }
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
      selectedMeetingId === GLOBAL_MEETINGS_ID
      && activeConversation
    ) {
      const meeting = meetings.find((item) => item.id === meetingId);
      if (!meeting || !isGlobalChatAvailable(meeting)) return;
      setConversations((previous) => previous.map((conversation) => (
        conversation.id === activeConversation.id
          ? {
            ...conversation,
            deepDiveMeetingId: meetingId,
            updatedAt: Date.now(),
          }
          : conversation
      )));
      setQuestion("");
      setExpandedSources({});
      inputRef.current?.focus();
      return;
    }

    if (
      selectedMeetingId !== GLOBAL_MEETINGS_ID
      || !activeConversation
      || activeConversation.messages.length === 0
    ) {
      selectMeeting(meetingId, { preserveMessages: true });
      return;
    }
  }

  function returnToGlobalMeetingSearch() {
    if (!activeConversation?.deepDiveMeetingId) return;
    setConversations((previous) => previous.map((conversation) => (
      conversation.id === activeConversation.id
        ? {
          ...conversation,
          deepDiveMeetingId: null,
          updatedAt: Date.now(),
        }
        : conversation
    )));
    setQuestion("");
    setExpandedSources({});
    inputRef.current?.focus();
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

    if (meetingId === selectedMeetingId) {
      if (
        meetingId === GLOBAL_MEETINGS_ID
        && activeConversation?.deepDiveMeetingId
      ) {
        returnToGlobalMeetingSearch();
      }
      return;
    }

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
      const response = await authenticatedFetch(`${API_BASE}/api/local-recordings`, {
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

      let activeJob = {
        job_id: data.job_id,
        status: "queued",
        progress_percent: 0,
        current_stage: "queued",
        stages: {
          diarization: "pending",
          clean_transcript: "pending",
          embeddings: "pending",
        },
      };
      try {
        activeJob = (await refreshActiveProcessingJob()) || activeJob;
      } catch (statusError) {
        console.error("Could not load the queued recording status.", statusError);
      }
      setUploadNotice({
        kind: "info",
        message: data.fallback_used
          ? "The local video was invalid. Processing the selected Zoho recording instead..."
          : "Recording queued for processing on the GPU worker...",
      });
      setProcessingJob(activeJob);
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

    const requestMeetingId = isGlobalChat
      ? activeConversation?.deepDiveMeetingId || null
      : selectedMeetingId;
    const requestScope = isGlobalChat && !requestMeetingId
      ? "global"
      : "meeting";
    const userMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: currentQuestion,
      scope: requestScope,
      meetingId: requestMeetingId || GLOBAL_MEETINGS_ID,
    };

    const previousHistory = messages
      .filter((message) => !message.error)
      .filter((message) => (
        !requestMeetingId || message.meetingId === requestMeetingId
      ))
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
      const response = await authenticatedFetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question: currentQuestion,
          history: previousHistory,
          recording_id: requestMeetingId,
          scope: requestScope,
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
        answerType: data.answer_type || "generated",
        scope: requestScope,
        meetingId: requestMeetingId || GLOBAL_MEETINGS_ID,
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

  const isGlobalChat = selectedMeetingId === GLOBAL_MEETINGS_ID;
  const deepDiveMeetingId = isGlobalChat
    ? activeConversation?.deepDiveMeetingId || null
    : null;
  const deepDiveMeeting = meetings.find(
    (meeting) => meeting.id === deepDiveMeetingId,
  ) || null;
  const selectedMeeting = isGlobalChat
    ? null
    : meetings.find((meeting) => meeting.id === selectedMeetingId) || meetings[0] || null;
  const selectedMeetingReady = isGlobalChat
    ? deepDiveMeetingId
      ? !!deepDiveMeeting && isGlobalChatAvailable(deepDiveMeeting)
      : meetings.some(isGlobalChatAvailable)
    : !!selectedMeeting?.chat_available;
  const selectedMeetingStatus = isGlobalChat
    ? `${meetings.filter(isGlobalChatAvailable).length} meetings searchable`
    : getMeetingStatusLabel(selectedMeeting);
  const parentConversation = activeConversation?.parentConversationId
    ? conversations.find(
      (conversation) => conversation.id === activeConversation.parentConversationId,
    )
    : null;

  async function handleLogin(event) {
    event.preventDefault();
    setLoginError("");
    setLoginPending(true);
    try {
      await login({ username: loginUsername, password: loginPassword });
      setLoginPassword("");
    } catch (error) {
      setLoginError(error instanceof Error ? error.message : "Sign-in failed.");
    } finally {
      setLoginPending(false);
    }
  }

  if (authLoading) {
    return <main className="auth-screen" role="status">Loading sign-in...</main>;
  }
  if (!isAuthenticated) {
    return (
      <main className="auth-screen">
        <h1>Meeting<span>IQ</span></h1>
        <p>Sign in to access your meeting workspace.</p>
        <form className="auth-form" onSubmit={handleLogin}>
          <label>
            Username
            <input
              autoComplete="username"
              autoFocus
              maxLength={255}
              onChange={(event) => setLoginUsername(event.target.value)}
              required
              value={loginUsername}
            />
          </label>
          <label>
            Password
            <input
              autoComplete="current-password"
              maxLength={1024}
              onChange={(event) => setLoginPassword(event.target.value)}
              required
              type="password"
              value={loginPassword}
            />
          </label>
          {loginError && <p className="auth-error" role="alert">{loginError}</p>}
          <button type="submit" disabled={loginPending}>
            {loginPending ? "Signing in..." : "Sign in"}
          </button>
        </form>
      </main>
    );
  }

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
                <span>{meetings.filter(isGlobalChatAvailable).length} ready to search together</span>
              </div>
              <span className={`meeting-dot ${meetings.some(isGlobalChatAvailable) ? "meeting-ready" : "meeting-not-ready"}`} />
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
            {deepDiveMeetingId && (
              <button
                type="button"
                className="deep-dive-return-button"
                onClick={returnToGlobalMeetingSearch}
                title="Return to global meeting search"
                aria-label={`Deep dive: ${meetingTitleOverrides[deepDiveMeetingId] || deepDiveMeeting?.title || "Selected meeting"}. Return to all meetings.`}
              >
                <Layers3 size={14} />
                Deep dive: {meetingTitleOverrides[deepDiveMeetingId] || deepDiveMeeting?.title || "Selected meeting"}
                <span>· Back to all meetings</span>
              </button>
            )}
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
            {!isLocalDevelopment && (
              <button
                className="icon-button"
                type="button"
                onClick={logout}
                aria-label="Sign out"
                title="Sign out"
              >
                <LogOut size={18} />
              </button>
            )}
          </div>
        </header>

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
                      {message.role === "assistant"
                        && !message.error
                        && message.answerType !== "extractive_overview" && (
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
                                <span>
                                  <strong>{meeting.title}</strong>
                                  <small>
                                    Deep dive · {meeting.passage_count} relevant
                                    {meeting.passage_count === 1 ? " moment" : " moments"}
                                  </small>
                                </span>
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
                            const timestampLabel = getTimestampLabel(source);

                            return (
                              <div className="source-item" key={sourceKey}>
                                <button
                                  className="source-toggle"
                                  onClick={() => toggleSource(message.id, index)}
                                >
                                  {timestampLabel && (
                                    <span className="timestamp-chip">
                                      {timestampLabel}
                                    </span>
                                  )}
                                  {source.meeting_title && (
                                    <span className="source-meeting-title">{source.meeting_title}</span>
                                  )}
                                  <span className="source-preview">
                                    {removeInlineTranscriptSpeakerLabels(source.text)}
                                  </span>
                                  <span className="source-expand">
                                    {expanded ? "−" : "+"}
                                  </span>
                                </button>

                                {expanded && (
                                  <div className="source-expanded">
                                    {removeInlineTranscriptSpeakerLabels(source.text)}
                                  </div>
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
                      <small>
                        {deepDiveMeetingId
                          ? "Searching this meeting's transcript and preparing your answer."
                          : isGlobalChat
                            ? "Searching across ready meetings and preparing your answer."
                            : "Searching transcript evidence and preparing your answer."}
                      </small>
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
                  ? deepDiveMeetingId
                    ? `Ask about ${meetingTitleOverrides[deepDiveMeetingId] || deepDiveMeeting?.title || "this meeting"}...`
                    : isGlobalChat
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
      </main>
    </div>
  );
}

export default App;
