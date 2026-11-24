import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { getSpeakerDisplayLabel } from "./speakerLabel.js";
import SpeakerReviewView from "./SpeakerReviewView.jsx";
import { API_BASE } from "./speakerReviewApi.js";
import {
  Activity,
  Bot,
  Clock3,
  FileText,
  Menu,
  MessageSquare,
  Plus,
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
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);
  const [expandedSources, setExpandedSources] = useState({});
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [meetings, setMeetings] = useState([]);
  const [selectedMeetingId, setSelectedMeetingId] = useState(null);
  const [speakerReviewOpen, setSpeakerReviewOpen] = useState(false);
  const [uploadingRecording, setUploadingRecording] = useState(false);
  const [uploadNotice, setUploadNotice] = useState(null);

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
    const chatArea = chatAreaRef.current;
    if (!chatArea) return;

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
          if (preferredMeetingId && list.some((meeting) => meeting.id === preferredMeetingId)) {
            return preferredMeetingId;
          }
          if (current && list.some((meeting) => meeting.id === current)) return current;
          return (list.find((meeting) => meeting.chat_available) || list[0]).id;
        });
      } else {
        setSelectedMeetingId(null);
      }
    } catch {
      setMeetings([]);
      setSelectedMeetingId(null);
    }
  }

  async function selectMeeting(meetingId) {
    if (!meetingId) return;

    setSelectedMeetingId(meetingId);
    setMessages([]);
    setQuestion("");
    setExpandedSources({});

    const meeting = meetings.find((item) => item.id === meetingId);
    if (!meeting?.chat_available) return;

    try {
      await fetch(`${API_BASE}/api/select-recording`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ recording_id: meetingId }),
      });
    } catch {
      // Ignore selection errors here; the backend will still use the selected recording on the next chat request.
    }
  }

  async function processLocalVideo(file = null) {
    if (uploadingRecording || !backendOnline) return;

    const formData = new FormData();
    if (file) formData.append("video", file, file.name);
    if (selectedMeetingId && !selectedMeetingId.startsWith("local_")) {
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
        if (job.status === "failed") {
          throw new Error(job.error || "Recording processing failed.");
        }

        if (job.status === "completed") {
          const result = job.result || {};
          setMessages([]);
          await loadMeetings(result.recording_id);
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

    const previousHistory = messages.map((message) => ({
      role: message.role,
      content: message.content,
    }));

    setMessages((previous) => [...previous, userMessage]);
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
          recording_id: selectedMeetingId,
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
      };

      setMessages((previous) => [...previous, assistantMessage]);
      setBackendOnline(true);
    } catch (error) {
      setMessages((previous) => [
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
    setMessages([]);
    setQuestion("");
    setExpandedSources({});
    inputRef.current?.focus();
  }

  function toggleSource(messageId, sourceIndex) {
    const key = `${messageId}-${sourceIndex}`;

    setExpandedSources((previous) => ({
      ...previous,
      [key]: !previous[key],
    }));
  }

  const selectedMeeting = meetings.find((meeting) => meeting.id === selectedMeetingId) || meetings[0] || null;
  const selectedMeetingReady = !!selectedMeeting?.chat_available;
  const selectedMeetingStatus = getMeetingStatusLabel(selectedMeeting);

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "" : "sidebar-hidden"}`}>
        <div className="brand">
          <div className="brand-icon">
            <Activity size={23} />
          </div>
          <div className="brand-text">
            <h2>ZohoMeetingIQ</h2>
            <span>Meeting intelligence</span>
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

        <div className="sidebar-section">
          <span className="section-label">WORKSPACE</span>

          {meetings.length > 0 ? (
            meetings.map((meeting) => (
              <button
                key={meeting.id}
                type="button"
                className={`workspace-card ${selectedMeetingId === meeting.id ? "selected" : ""}`}
                onClick={() => selectMeeting(meeting.id)}
              >
                <div className="workspace-icon">
                  <Video size={19} />
                </div>
                <div className="workspace-info">
                  <strong>{meeting.title || `Meeting ${meeting.id.slice(-4)}`}</strong>
                  <span>{getMeetingStatusLabel(meeting)}</span>
                </div>
                <span className={`meeting-dot ${meeting.chat_available ? "meeting-ready" : "meeting-not-ready"}`} />
              </button>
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

        <div className="sidebar-section history-section">
          <span className="section-label">CURRENT SESSION</span>

          {messages.length === 0 ? (
            <div className="empty-history">
              <MessageSquare size={17} />
              <span>Your conversations will appear here.</span>
            </div>
          ) : (
            <div className="history-item">
              <MessageSquare size={16} />
              <span>{messages.find((m) => m.role === "user")?.content || "Conversation"}</span>
            </div>
          )}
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

            <div className="mobile-brand">
              <Sparkles size={19} />
              <strong>ZohoMeetingIQ</strong>
            </div>

            <div className="meeting-label">
              <span className="meeting-indicator" />
              {selectedMeeting ? selectedMeeting.title : "No active meeting"}
            </div>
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

            <button className="icon-button" onClick={startNewChat} title="Clear conversation">
              <Trash2 size={18} />
            </button>
            <button
              className={`review-mode-toggle ${speakerReviewOpen ? "active" : ""}`}
              type="button"
              disabled={!selectedMeetingId}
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
        <section className="chat-area" ref={chatAreaRef} aria-live="polite">
          {uploadNotice && (
            <div
              className={`local-upload-notice ${uploadNotice.kind}`}
              role={uploadNotice.kind === "error" ? "alert" : "status"}
            >
              {uploadNotice.message}
            </div>
          )}
          {messages.length === 0 ? (
            <div className="welcome-screen">
              <div className="welcome-icon">
                <div className="welcome-icon-inner">
                  <Sparkles size={32} />
                </div>
              </div>

              <div className="welcome-eyebrow">
                <span /> YOUR AI MEETING ASSISTANT
              </div>

              <h1>
                Your meetings.
                <br />
                <span>Understood.</span>
              </h1>

              <p className="welcome-description">
                Ask questions about your recorded meeting. Find important
                discussions, decisions and details with precise timestamps.
              </p>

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
                      {message.role === "user" ? "You" : "ZohoMeetingIQ"}
                      {message.role === "assistant" && !message.error && (
                        <span className="ai-label">AI GENERATED</span>
                      )}
                    </div>

                    <div className={`message-bubble ${message.error ? "error-bubble" : ""}`}>
                      {message.role === "assistant" ? (
                        <ReactMarkdown>{message.content}</ReactMarkdown>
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

                            return (
                              <div className="source-item" key={sourceKey}>
                                <button
                                  className="source-toggle"
                                  onClick={() => toggleSource(message.id, index)}
                                >
                                  <span className="timestamp-chip">
                                    {source.timestamp || "Timestamp unavailable"}
                                  </span>
                                  <span className="source-identity">
                                    {identityLabel}
                                  </span>
                                  {source.identity_status && source.identity_status !== "UNKNOWN" && (
                                    <span className="source-identity-status">
                                      {source.identity_status}
                                    </span>
                                  )}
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
                              </div>
                            );
                          })}
                        </div>
                      </div>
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
                    <div className="message-author">ZohoMeetingIQ</div>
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
                ? "ZohoMeetingIQ is preparing your answer..."
                : selectedMeetingReady
                  ? `Ask anything about ${selectedMeeting.title}...`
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
    </div>
  );
}

export default App;
