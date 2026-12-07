import { useState } from "react";

function formatCompact(value) {
  if (value === null || value === undefined || value === -1) return "Restricted";
  const num = Number(value);
  if (Number.isNaN(num)) return "Restricted";
  if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M`;
  if (num >= 1_000) return `${(num / 1_000).toFixed(1)}K`;
  return num.toLocaleString();
}

function formatDuration(seconds) {
  if (seconds === null || seconds === undefined) return "N/A";
  const total = Math.max(0, Math.round(Number(seconds)));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}m ${secs}s`;
}

function formatUploadDate(raw) {
  if (!raw || raw.length !== 8) return raw || "N/A";
  return `${raw.slice(6, 8)}-${raw.slice(4, 6)}-${raw.slice(0, 4)}`;
}

export default function VideoCard({
  label,
  url,
  data,
  onViewTranscript,
  onSaveMetrics,
}) {
  const [imgFailed, setImgFailed] = useState(false);
  const [editing, setEditing] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState("");
  const [draft, setDraft] = useState({
    views: "",
    likes: "",
    comments: "",
    follower_count: "",
  });

  const openEditor = () => {
    setSaveError("");
    setDraft({
      views: data?.views ?? "",
      likes: data?.likes ?? "",
      comments: data?.comments ?? "",
      follower_count: data?.follower_count ?? "",
    });
    setEditing((prev) => !prev);
  };

  const handleSave = async (e) => {
    e.preventDefault();
    setSaving(true);
    setSaveError("");
    try {
      const payload = { video_id: label };
      for (const key of ["views", "likes", "comments", "follower_count"]) {
        if (draft[key] !== "" && draft[key] !== null) {
          payload[key] = Number(draft[key]);
        }
      }
      await onSaveMetrics(payload);
      setEditing(false);
    } catch (err) {
      setSaveError(err.response?.data?.detail || err.message || "Failed to save metrics.");
    } finally {
      setSaving(false);
    }
  };

  const platformName =
    data?.platform === "instagram" ? "Instagram Reel" : "YouTube";
  const watchLabel =
    data?.platform === "instagram" ? "Watch on Instagram" : "Watch on YouTube";

  return (
    <div className="glass-card video-card">
      <div className="card-header">
        <span className={`video-badge badge-${label.toLowerCase()}`}>
          Video {label}
        </span>
        {data && (
          <span className={`platform-pill ${data.platform}`}>
            {platformName}
          </span>
        )}
      </div>

      {data ? (
        <>
          {data.thumbnail && !imgFailed ? (
            <img
              src={data.thumbnail}
              alt={`Video ${label}`}
              className="video-thumb"
              onError={() => setImgFailed(true)}
            />
          ) : (
            <div className="video-thumb-fallback">
              <span>{platformName}</span>
              <small>{data.creator || `Video ${label}`}</small>
            </div>
          )}

          <div className="video-title-row">
            <h3 className="video-title" title={data.title}>
              {data.title}
            </h3>
            <a
              href={data.url || url}
              target="_blank"
              rel="noreferrer"
              className="watch-link"
            >
              ▶ {watchLabel}
            </a>
          </div>

          <div className="creator-bar">
            <div>
              <span className="meta-label">Creator</span>
              <strong>{data.creator || "Unknown"}</strong>
            </div>
            <div>
              <span className="meta-label">Followers</span>
              <strong>{formatCompact(data.follower_count)}</strong>
            </div>
            <div>
              <span className="meta-label">Engagement</span>
              <strong className="engagement-highlight">
                {data.engagement_rate ?? 0}%
              </strong>
            </div>
          </div>

          <div className="metrics-grid">
            <div className="metric-box">
              <span className="meta-label">Views</span>
              <strong>{formatCompact(data.views)}</strong>
            </div>
            <div className="metric-box">
              <span className="meta-label">Likes</span>
              <strong className="metric-teal">{formatCompact(data.likes)}</strong>
            </div>
            <div className="metric-box">
              <span className="meta-label">Comments</span>
              <strong>{formatCompact(data.comments)}</strong>
            </div>
            <div className="metric-box">
              <span className="meta-label">Duration</span>
              <strong>{formatDuration(data.duration)}</strong>
            </div>
            <div className="metric-box">
              <span className="meta-label">Uploaded</span>
              <strong>{formatUploadDate(data.upload_date)}</strong>
            </div>
            <div className="metric-box">
              <span className="meta-label">Chunks</span>
              <strong>
                {data.chunks_stored} ({data.transcript_source || "whisper"})
              </strong>
            </div>
          </div>

          <div className="hook-box">
            <span className="hook-label">First 5s Hook</span>
            <p className="hook-text">
              {data.hook_text || "No spoken hook detected."}
            </p>
          </div>

          {data.hashtags && data.hashtags.length > 0 && (
            <div className="hashtags-row">
              {data.hashtags.slice(0, 8).map((tag) => (
                <span key={tag} className="hashtag-pill">
                  {tag}
                </span>
              ))}
              {data.hashtags.length > 8 && (
                <span className="hashtag-pill muted">
                  +{data.hashtags.length - 8}
                </span>
              )}
            </div>
          )}

          {data.missing_metrics && data.missing_metrics.length > 0 && (
            <p className="missing-note">
              Platform hid: {data.missing_metrics.join(", ")}. You can fill them manually if needed.
            </p>
          )}

          <div className="card-actions">
            <button
              type="button"
              className="secondary-btn"
              onClick={() => onViewTranscript(label)}
            >
              View Transcript
            </button>
            <button
              type="button"
              className="ghost-btn"
              onClick={openEditor}
            >
              {editing ? "Cancel Edit" : "Edit Metrics"}
            </button>
          </div>

          {editing && (
            <form className="metrics-editor" onSubmit={handleSave}>
              <div className="editor-grid">
                <label>
                  Views
                  <input
                    type="number"
                    min="0"
                    value={draft.views}
                    onChange={(e) =>
                      setDraft((d) => ({ ...d, views: e.target.value }))
                    }
                  />
                </label>
                <label>
                  Likes
                  <input
                    type="number"
                    min="0"
                    value={draft.likes}
                    onChange={(e) =>
                      setDraft((d) => ({ ...d, likes: e.target.value }))
                    }
                  />
                </label>
                <label>
                  Comments
                  <input
                    type="number"
                    min="0"
                    value={draft.comments}
                    onChange={(e) =>
                      setDraft((d) => ({ ...d, comments: e.target.value }))
                    }
                  />
                </label>
                <label>
                  Followers
                  <input
                    type="number"
                    min="0"
                    value={draft.follower_count}
                    onChange={(e) =>
                      setDraft((d) => ({
                        ...d,
                        follower_count: e.target.value,
                      }))
                    }
                  />
                </label>
              </div>
              {saveError && <p className="editor-error">{saveError}</p>}
              <button
                type="submit"
                className="primary-btn small-btn"
                disabled={saving}
              >
                {saving ? "Saving..." : "Recalculate & Save"}
              </button>
            </form>
          )}
        </>
      ) : (
        <div className="empty-card">
          <p>Paste a YouTube or Instagram Reel URL above and click Analyze Videos.</p>
        </div>
      )}
    </div>
  );
}
