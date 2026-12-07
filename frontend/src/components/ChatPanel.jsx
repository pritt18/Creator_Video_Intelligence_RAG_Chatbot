import { useEffect, useRef, useState } from "react";

const QUICK_PROMPTS = [
  "Why did Video A get more engagement than Video B?",
  "What's the engagement rate of each?",
  "Compare the hooks in the first 5 seconds.",
  "Who's the creator of Video B and what's their follower count?",
  "Suggest improvements for B based on what worked in A.",
];

function renderInlineSegments(line) {
  const tokens = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return tokens.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code key={idx} className="inline-code">
          {part.slice(1, -1)}
        </code>
      );
    }
    return part;
  });
}

function FormattedContent({ text, streaming }) {
  if (!text) {
    return streaming ? <span className="cursor-blink">▍</span> : null;
  }

  const lines = text.split("\n");
  return (
    <div className="formatted-body">
      {lines.map((rawLine, idx) => {
        const trimmed = rawLine.trim();
        const isLast = idx === lines.length - 1;
        const cursor = isLast && streaming ? <span className="cursor-blink">▍</span> : null;

        if (!trimmed) {
          return <div key={idx} style={{ height: "4px" }} />;
        }

        const bulletMatch = trimmed.match(/^([*-])\s+(.*)$/);
        if (bulletMatch) {
          return (
            <div key={idx} className="formatted-bullet">
              <span className="formatted-bullet-dot" aria-hidden="true">•</span>
              <span>
                {renderInlineSegments(bulletMatch[2])}
                {cursor}
              </span>
            </div>
          );
        }

        const headingMatch = trimmed.match(/^#{1,4}\s+(.*)$/);
        if (headingMatch) {
          return (
            <p key={idx} className="formatted-para">
              <strong>{renderInlineSegments(headingMatch[1])}</strong>
              {cursor}
            </p>
          );
        }

        return (
          <p key={idx} className="formatted-para">
            {renderInlineSegments(rawLine)}
            {cursor}
          </p>
        );
      })}
    </div>
  );
}

export default function ChatPanel({
  messages,
  streaming,
  videosReady,
  onSendQuestion,
  onStopStreaming,
  onCompareVideos,
  onResetChat,
}) {
  const [question, setQuestion] = useState("");
  const [expandedMsgIdx, setExpandedMsgIdx] = useState(null);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streaming]);

  const submitQuestion = (text) => {
    const trimmed = text.trim();
    if (!trimmed || streaming) return;
    setQuestion("");
    onSendQuestion(trimmed);
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitQuestion(question);
    }
  };

  return (
    <div className="glass-card chat-panel">
      <div className="chat-header">
        <div>
          <h2>AI Analyst Chat</h2>
          <span className="chat-subtitle">
            Streaming RAG · Grounded Citations · Multi-Turn Memory
          </span>
        </div>
        <div className="chat-header-actions">
          <button
            type="button"
            className="purple-outline-btn small-btn"
            onClick={onCompareVideos}
            disabled={!videosReady || streaming}
          >
            Full Comparison
          </button>
          <button
            type="button"
            className="ghost-btn small-btn"
            onClick={() => {
              setExpandedMsgIdx(null);
              onResetChat();
            }}
          >
            New Chat
          </button>
        </div>
      </div>

      <div className="prompt-chips">
        {QUICK_PROMPTS.map((prompt) => (
          <button
            key={prompt}
            type="button"
            className="chip-btn"
            disabled={streaming || !videosReady}
            onClick={() => submitQuestion(prompt)}
          >
            {prompt}
          </button>
        ))}
      </div>

      <div className="chat-messages">
        {messages.length === 0 ? (
          <div className="chat-empty">
            <span className="chat-empty-icon" aria-hidden="true">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
              </svg>
            </span>
            <p>
              {videosReady
                ? "Videos indexed. Ask anything or pick a prompt above — follow-up questions remember context."
                : "Process two videos first to unlock grounded RAG Q&A."}
            </p>
          </div>
        ) : (
          messages.map((msg, idx) => (
            <div key={idx} className={`chat-msg msg-${msg.role.toLowerCase()}`}>
              <div className="msg-role-row">
                <span className="msg-role">{msg.role}</span>
                {msg.streaming && <span className="streaming-dot">Streaming</span>}
              </div>

              {msg.role === "Assistant" ? (
                <FormattedContent text={msg.content} streaming={msg.streaming} />
              ) : (
                <div className="msg-content">
                  {msg.content}
                  {msg.streaming && <span className="cursor-blink">▍</span>}
                </div>
              )}

              {msg.sources && msg.sources.length > 0 && (
                <div className="msg-citations">
                  <div className="citation-pills">
                    {msg.sources.map((src, sIdx) => (
                      <button
                        key={`${src.video_id}_${src.chunk_id}_${sIdx}`}
                        type="button"
                        className={`citation-pill pill-${String(src.video_id).toLowerCase()}`}
                        onClick={() =>
                          setExpandedMsgIdx(
                            expandedMsgIdx === `${idx}-${sIdx}` ? null : `${idx}-${sIdx}`
                          )
                        }
                        title="Click to inspect cited transcript chunk"
                      >
                        Video {src.video_id} · Chunk #{src.chunk_id}
                        {src.timestamp_label ? ` (${src.timestamp_label})` : ""}
                        {src.is_hook ? " · Hook" : ""}
                      </button>
                    ))}
                  </div>

                  {msg.sources.map(
                    (src, sIdx) =>
                      expandedMsgIdx === `${idx}-${sIdx}` && (
                        <div key={`detail-${sIdx}`} className="citation-preview">
                          <div className="citation-preview-head">
                            <strong>
                              Video {src.video_id} — Chunk #{src.chunk_id} (
                              {src.timestamp_label || "00:00"})
                            </strong>
                            {src.score !== null && src.score !== undefined && (
                              <span>Similarity: {(src.score * 100).toFixed(0)}%</span>
                            )}
                          </div>
                          <p>{src.text}</p>
                        </div>
                      )
                  )}
                </div>
              )}
            </div>
          ))
        )}
        <div ref={bottomRef} />
      </div>

      <div className="chat-input-bar">
        <input
          type="text"
          className="input-box chat-input"
          placeholder={
            videosReady
              ? "Ask a follow-up or compare hooks, metrics, pacing..."
              : "Analyze Video A and Video B first..."
          }
          value={question}
          disabled={!videosReady || streaming}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
        />
        {streaming ? (
          <button
            type="button"
            className="secondary-btn chat-send-btn"
            onClick={onStopStreaming}
          >
            Stop
          </button>
        ) : (
          <button
            type="button"
            className="primary-btn chat-send-btn"
            disabled={!videosReady || !question.trim()}
            onClick={() => submitQuestion(question)}
          >
            Send
          </button>
        )}
      </div>
    </div>
  );
}
