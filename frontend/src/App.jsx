import { useEffect, useRef, useState } from "react";
import axios from "axios";
import "./App.css";
import VideoCard from "./components/VideoCard";
import ChatPanel from "./components/ChatPanel";
import StatsChart from "./components/StatsChart";
import { detectTextDirection } from "./utils/textDirection";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";
const LAST_THREAD_STORAGE_KEY = "creator_rag_last_thread_id";

function newThreadId() {
  return `thread_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function readSavedThreadId() {
  try {
    return window.localStorage.getItem(LAST_THREAD_STORAGE_KEY) || "";
  } catch {
    return "";
  }
}

function saveLastThreadId(tid) {
  try {
    if (tid) {
      window.localStorage.setItem(LAST_THREAD_STORAGE_KEY, tid);
    } else {
      window.localStorage.removeItem(LAST_THREAD_STORAGE_KEY);
    }
  } catch {
    // Ignore storage quota / privacy mode restrictions
  }
}

function App() {
  const [videoAUrl, setVideoAUrl] = useState("");
  const [videoBUrl, setVideoBUrl] = useState("");
  const [videoAData, setVideoAData] = useState(null);
  const [videoBData, setVideoBData] = useState(null);

  const [threadId, setThreadId] = useState(newThreadId);
  const [messages, setMessages] = useState([]);
  const [streaming, setStreaming] = useState(false);

  const [processing, setProcessing] = useState(false);
  const [errorBanner, setErrorBanner] = useState("");

  const [savedSession, setSavedSession] = useState(null);
  const [restoringSession, setRestoringSession] = useState(false);

  const [transcriptModal, setTranscriptModal] = useState(null);
  const streamAbortRef = useRef(null);

  useEffect(() => {
    // Start a fresh UI session on page load/refresh; offer explicit opt-in restore if prior videos exist.
    axios
      .get(`${API_URL}/videos`)
      .then((res) => {
        if (res.data?.video_a && res.data?.video_b) {
          setSavedSession({
            videoA: res.data.video_a,
            videoB: res.data.video_b,
            threadId: readSavedThreadId(),
          });
        }
      })
      .catch(() => {});

    return () => {
      streamAbortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!transcriptModal) return;
    const onKeyDown = (e) => {
      if (e.key === "Escape") setTranscriptModal(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [transcriptModal]);

  const stopStreaming = () => {
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    setStreaming(false);
  };

  const restoreSavedSession = async (includeChat = true) => {
    if (!savedSession) return;
    setRestoringSession(true);
    setErrorBanner("");
    try {
      const { videoA, videoB, threadId: priorThreadId } = savedSession;
      setVideoAData(videoA);
      setVideoBData(videoB);
      setVideoAUrl(videoA.url || "");
      setVideoBUrl(videoB.url || "");

      if (includeChat && priorThreadId) {
        const res = await axios.get(`${API_URL}/chat/history/${priorThreadId}`);
        const restoredMsgs = res.data?.messages || [];
        if (restoredMsgs.length > 0) {
          setThreadId(priorThreadId);
          setMessages(restoredMsgs);
        } else {
          const freshTid = newThreadId();
          setThreadId(freshTid);
          setMessages([]);
        }
      } else {
        const freshTid = newThreadId();
        setThreadId(freshTid);
        setMessages([]);
      }
      setSavedSession(null);
    } catch {
      setErrorBanner("Failed to restore previous session chat history; loaded saved videos into a fresh chat.");
      setThreadId(newThreadId());
      setMessages([]);
      setSavedSession(null);
    } finally {
      setRestoringSession(false);
    }
  };

  const processVideos = async (e) => {
    e?.preventDefault();
    if (!videoAUrl.trim() || !videoBUrl.trim()) {
      setErrorBanner("Please provide both Video A and Video B URLs.");
      return;
    }

    stopStreaming();
    setErrorBanner("");
    setSavedSession(null);
    setProcessing(true);
    try {
      const res = await axios.post(`${API_URL}/process-videos`, {
        video_a_url: videoAUrl.trim(),
        video_b_url: videoBUrl.trim(),
      });
      const freshTid = newThreadId();
      setVideoAData(res.data.video_a);
      setVideoBData(res.data.video_b);
      setThreadId(freshTid);
      saveLastThreadId(freshTid);
      setMessages([
        {
          role: "System",
          content:
            "Both videos have been transcribed, chunked with timestamps, and indexed in ChromaDB.",
        },
      ]);
    } catch (err) {
      const detail =
        err.response?.data?.detail ||
        err.message ||
        "Failed to process videos.";
      setErrorBanner(detail);
    } finally {
      setProcessing(false);
    }
  };

  const handleSaveMetrics = async (payload) => {
    const res = await axios.patch(`${API_URL}/videos/metrics`, payload);
    const updated = res.data.video;
    if (updated.video_id === "A") setVideoAData(updated);
    if (updated.video_id === "B") setVideoBData(updated);
  };

  const sendQuestion = async (questionText) => {
    setErrorBanner("");
    setStreaming(true);

    const userMessage = { role: "User", content: questionText };
    const assistantPlaceholder = {
      role: "Assistant",
      content: "",
      sources: [],
      streaming: true,
    };

    setMessages((prev) => [...prev, userMessage, assistantPlaceholder]);

    const updateLastAssistant = (updater) => {
      setMessages((prev) => {
        const next = [...prev];
        const idx = next.length - 1;
        if (idx >= 0 && next[idx].role === "Assistant") {
          next[idx] = updater(next[idx]);
        }
        return next;
      });
    };

    streamAbortRef.current?.abort();
    const controller = new AbortController();
    streamAbortRef.current = controller;

    try {
      const response = await fetch(`${API_URL}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: questionText, thread_id: threadId }),
        signal: controller.signal,
      });

      if (!response.ok || !response.body) {
        throw new Error(`Server error (${response.status})`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      const processFrame = (frame) => {
        const lines = frame.split("\n");
        let eventType = "message";
        const dataParts = [];
        for (const line of lines) {
          if (line.startsWith("event:")) {
            eventType = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataParts.push(line.slice(5).trim());
          }
        }
        const dataLine = dataParts.join("\n");
        if (!dataLine) return;

        const payload = JSON.parse(dataLine);
        if (eventType === "sources") {
          updateLastAssistant((msg) => ({
            ...msg,
            sources: payload.sources || [],
          }));
        } else if (eventType === "token") {
          updateLastAssistant((msg) => ({
            ...msg,
            content: msg.content + (payload.token || ""),
          }));
        } else if (eventType === "error") {
          updateLastAssistant((msg) => ({
            ...msg,
            content: `${msg.content}\n\n[Stream error: ${payload.error || "Unknown error"}]`.trim(),
            streaming: false,
          }));
        } else if (eventType === "done") {
          saveLastThreadId(threadId);
          updateLastAssistant((msg) => ({
            ...msg,
            content: payload.answer || msg.content,
            streaming: false,
          }));
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";
        for (const frame of frames) {
          processFrame(frame);
        }
      }

      if (buffer.trim()) {
        processFrame(buffer.trim());
      }

      updateLastAssistant((msg) => ({ ...msg, streaming: false }));
    } catch (err) {
      if (err.name === "AbortError") {
        updateLastAssistant((msg) => ({
          ...msg,
          content: msg.content ? `${msg.content}\n\n[Stopped]` : "[Stopped]",
          streaming: false,
        }));
      } else {
        updateLastAssistant((msg) => ({
          ...msg,
          content: `Failed to stream answer: ${err.message}`,
          streaming: false,
        }));
      }
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
      }
      setStreaming(false);
    }
  };

  const compareVideos = async () => {
    setErrorBanner("");
    streamAbortRef.current?.abort();
    const controller = new AbortController();
    streamAbortRef.current = controller;
    setStreaming(true);
    setMessages((prev) => [
      ...prev,
      { role: "User", content: "Generate a full side-by-side comparison." },
      { role: "Assistant", content: "Analyzing both videos...", streaming: true },
    ]);

    try {
      const res = await axios.get(`${API_URL}/compare`, {
        signal: controller.signal,
        timeout: 35000,
      });
      setMessages((prev) => {
        const next = [...prev];
        next[next.length - 1] = {
          role: "Assistant",
          content: res.data.answer,
          sources: res.data.sources || [],
          streaming: false,
        };
        return next;
      });
    } catch (err) {
      setMessages((prev) => {
        const next = [...prev];
        if (err.name === "CanceledError" || err.name === "AbortError") {
          next[next.length - 1] = {
            role: "Assistant",
            content: "[Stopped]",
            streaming: false,
          };
        } else {
          next[next.length - 1] = {
            role: "System",
            content: `Comparison failed: ${err.response?.data?.detail || err.message}`,
          };
        }
        return next;
      });
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
      }
      setStreaming(false);
    }
  };

  const handleResetChat = () => {
    stopStreaming();
    const freshTid = newThreadId();
    setThreadId(freshTid);
    saveLastThreadId("");
    setMessages([]);
  };

  const viewTranscript = async (videoId) => {
    try {
      const res = await axios.get(`${API_URL}/transcript/${videoId}`);
      setTranscriptModal({
        videoId,
        chunks: res.data.chunks || [],
        transcript: res.data.transcript || "",
      });
    } catch {
      setErrorBanner(`Transcript for Video ${videoId} is not available yet.`);
    }
  };

  const downloadReport = () => {
    if (!videoAData || !videoBData) return;
    const report = [
      "CREATOR RAG ANALYSIS REPORT",
      "===========================",
      "",
      `VIDEO A (${videoAData.platform})`,
      `Title: ${videoAData.title}`,
      `Creator: ${videoAData.creator} (Followers: ${videoAData.follower_count ?? "Restricted"})`,
      `Views: ${videoAData.views ?? "Restricted"} | Likes: ${videoAData.likes ?? "Restricted"} | Comments: ${videoAData.comments ?? "Restricted"}`,
      `Engagement Rate: ${videoAData.engagement_rate}%`,
      `First 5s Hook: ${videoAData.hook_text}`,
      `Hashtags: ${(videoAData.hashtags || []).join(" ")}`,
      "",
      `VIDEO B (${videoBData.platform})`,
      `Title: ${videoBData.title}`,
      `Creator: ${videoBData.creator} (Followers: ${videoBData.follower_count ?? "Restricted"})`,
      `Views: ${videoBData.views ?? "Restricted"} | Likes: ${videoBData.likes ?? "Restricted"} | Comments: ${videoBData.comments ?? "Restricted"}`,
      `Engagement Rate: ${videoBData.engagement_rate}%`,
      `First 5s Hook: ${videoBData.hook_text}`,
      `Hashtags: ${(videoBData.hashtags || []).join(" ")}`,
    ].join("\n");

    const blob = new Blob([report], { type: "text/plain" });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "creator-rag-report.txt";
    a.click();
    window.URL.revokeObjectURL(url);
  };

  const videosReady = Boolean(videoAData && videoBData);

  return (
    <div className="app-container">
      <header className="top-header">
        <div>
          <h1 className="main-title">Creator Video Intelligence & RAG</h1>
          <p className="subtitle">
            Compare YouTube &amp; Instagram Reels transcripts, opening hooks, and engagement metrics in real time
          </p>
        </div>
      </header>

      <form className="glass-card url-bar" onSubmit={processVideos}>
        <div className="url-inputs">
          <div className="url-field">
            <label htmlFor="video-a-url">Video A URL (YouTube or Instagram Reel)</label>
            <input
              id="video-a-url"
              className="input-box"
              type="text"
              placeholder="https://www.youtube.com/watch?v=..."
              value={videoAUrl}
              onChange={(e) => setVideoAUrl(e.target.value)}
            />
          </div>
          <div className="url-field">
            <label htmlFor="video-b-url">Video B URL (Instagram Reel or YouTube)</label>
            <input
              id="video-b-url"
              className="input-box"
              type="text"
              placeholder="https://www.instagram.com/reel/..."
              value={videoBUrl}
              onChange={(e) => setVideoBUrl(e.target.value)}
            />
          </div>
        </div>
        <button
          type="submit"
          className="primary-btn analyze-btn"
          disabled={processing}
        >
          {processing ? "Extracting & Indexing..." : "Analyze Videos"}
        </button>
      </form>

      {errorBanner && <div className="error-banner">{errorBanner}</div>}

      {savedSession && !videoAData && !videoBData && (
        <div className="glass-card resume-banner">
          <div className="resume-banner-info">
            <strong>Previous session available</strong>
            <span>
              {savedSession.videoA.title} vs {savedSession.videoB.title}
            </span>
          </div>
          <div className="resume-banner-actions">
            <button
              type="button"
              className="purple-outline-btn small-btn"
              disabled={restoringSession || processing}
              onClick={() => restoreSavedSession(true)}
            >
              {restoringSession ? "Restoring..." : "Resume Previous Session"}
            </button>
            <button
              type="button"
              className="ghost-btn small-btn"
              disabled={restoringSession}
              onClick={() => setSavedSession(null)}
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      <main className="workspace-grid">
        <section className="cards-column">
          <div className="video-grid">
            <VideoCard
              label="A"
              url={videoAUrl}
              data={videoAData}
              onViewTranscript={viewTranscript}
              onSaveMetrics={handleSaveMetrics}
            />
            <VideoCard
              label="B"
              url={videoBUrl}
              data={videoBData}
              onViewTranscript={viewTranscript}
              onSaveMetrics={handleSaveMetrics}
            />
          </div>
        </section>

        <section className="chat-column">
          <ChatPanel
            messages={messages}
            streaming={streaming}
            videosReady={videosReady}
            onSendQuestion={sendQuestion}
            onStopStreaming={stopStreaming}
            onCompareVideos={compareVideos}
            onResetChat={handleResetChat}
          />
        </section>
      </main>

      <StatsChart
        videoA={videoAData}
        videoB={videoBData}
        onDownloadReport={downloadReport}
      />

      {transcriptModal && (
        <div
          className="modal-backdrop"
          onClick={() => setTranscriptModal(null)}
        >
          <div
            className="modal-card"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <h2>Video {transcriptModal.videoId} Transcript</h2>
              <button
                type="button"
                className="ghost-btn small-btn"
                onClick={() => setTranscriptModal(null)}
              >
                Close
              </button>
            </div>
            <div className="modal-body">
              {transcriptModal.chunks.length > 0 ? (
                transcriptModal.chunks.map((chunk) => {
                  const chunkDir = detectTextDirection(
                    chunk.text,
                    chunk.language || transcriptModal.language
                  );
                  return (
                    <div key={chunk.chunk_id} className="transcript-chunk" dir="ltr">
                      <div className="chunk-meta" dir="ltr">
                        <span>Chunk #{chunk.chunk_id}</span>
                        <span>{chunk.timestamp_label}</span>
                        {chunk.is_hook && <span className="hook-tag">Hook</span>}
                      </div>
                      <p className="transcript-text" dir={chunkDir}>
                        {chunk.text}
                      </p>
                    </div>
                  );
                })
              ) : (
                <p
                  className="transcript-text"
                  dir={detectTextDirection(transcriptModal.transcript, transcriptModal.language)}
                >
                  {transcriptModal.transcript}
                </p>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
