import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

function isUnavailable(val) {
  return val === null || val === undefined || val === -1;
}

function pickWinner(valA, valB) {
  if (isUnavailable(valA) || isUnavailable(valB)) {
    return { label: "Unavailable (metric restricted)", muted: true };
  }
  const a = Number(valA);
  const b = Number(valB);
  if (a === b) return { label: "Tie", muted: false };
  return { label: a > b ? "Video A" : "Video B", muted: false };
}

function fmtNum(val) {
  if (isUnavailable(val)) return "Restricted";
  return Number(val).toLocaleString();
}

function fmtCompactTick(val) {
  const num = Number(val);
  if (Number.isNaN(num)) return String(val);
  if (num >= 1_000_000_000) return `${(num / 1_000_000_000).toFixed(1)}B`;
  if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M`;
  if (num >= 1_000) return `${(num / 1_000).toFixed(1)}K`;
  return String(num);
}

export default function StatsChart({ videoA, videoB, onDownloadReport }) {
  if (!videoA || !videoB) return null;

  const viewsUnavailable = isUnavailable(videoA.views) || isUnavailable(videoB.views);
  const viewsWinner = pickWinner(videoA.views, videoB.views);
  const engagementWinner = viewsUnavailable
    ? { label: "Unavailable (views restricted)", muted: true }
    : pickWinner(videoA.engagement_rate, videoB.engagement_rate);

  const charts = [
    {
      title: "Engagement Rate (%)",
      unavailable: viewsUnavailable,
      unavailableReason: "Platform did not expose views for one or both videos, so engagement rate cannot be fairly compared.",
      valALabel: isUnavailable(videoA.views) ? "Restricted" : `${videoA.engagement_rate}%`,
      valBLabel: isUnavailable(videoB.views) ? "Restricted" : `${videoB.engagement_rate}%`,
      isPercent: true,
      data: [
        {
          name: "Engagement %",
          VideoA: videoA.engagement_rate,
          VideoB: videoB.engagement_rate,
        },
      ],
    },
    {
      title: "Views",
      unavailable: viewsUnavailable,
      unavailableReason: "View count is restricted by the platform on one or both videos.",
      valALabel: fmtNum(videoA.views),
      valBLabel: fmtNum(videoB.views),
      isPercent: false,
      data: [
        {
          name: "Views",
          VideoA: videoA.views,
          VideoB: videoB.views,
        },
      ],
    },
    {
      title: "Likes",
      unavailable: isUnavailable(videoA.likes) || isUnavailable(videoB.likes),
      unavailableReason: "Like count is restricted by the platform on one or both videos.",
      valALabel: fmtNum(videoA.likes),
      valBLabel: fmtNum(videoB.likes),
      isPercent: false,
      data: [
        {
          name: "Likes",
          VideoA: videoA.likes,
          VideoB: videoB.likes,
        },
      ],
    },
    {
      title: "Comments",
      unavailable: isUnavailable(videoA.comments) || isUnavailable(videoB.comments),
      unavailableReason: "Comment count is restricted by the platform on one or both videos.",
      valALabel: fmtNum(videoA.comments),
      valBLabel: fmtNum(videoB.comments),
      isPercent: false,
      data: [
        {
          name: "Comments",
          VideoA: videoA.comments,
          VideoB: videoB.comments,
        },
      ],
    },
  ];

  return (
    <section className="glass-card analytics-section">
      <div className="analytics-header">
        <div>
          <h2>Analytics Dashboard</h2>
          <span className="chat-subtitle">
            Side-by-side performance breakdown
          </span>
        </div>
        <button
          type="button"
          className="secondary-btn"
          onClick={onDownloadReport}
        >
          Download Report
        </button>
      </div>

      <div className="winners-row">
        <div className="winner-card">
          <span>Views Winner</span>
          <strong className={viewsWinner.muted ? "winner-muted" : ""}>
            {viewsWinner.muted ? viewsWinner.label : `🏆 ${viewsWinner.label}`}
          </strong>
        </div>
        <div className="winner-card">
          <span>Engagement Winner</span>
          <strong className={engagementWinner.muted ? "winner-muted" : ""}>
            {engagementWinner.muted ? engagementWinner.label : `🔥 ${engagementWinner.label}`}
          </strong>
        </div>
      </div>

      <div className="charts-grid">
        {charts.map((chart) => (
          <div key={chart.title} className="chart-box">
            <h4>{chart.title}</h4>
            {chart.unavailable ? (
              <div className="chart-unavailable">
                <span className="chart-unavailable-title">Comparison unavailable</span>
                <p className="chart-unavailable-note">{chart.unavailableReason}</p>
                <div className="chart-unavailable-values">
                  <span>Video A: <strong>{chart.valALabel}</strong></span>
                  <span>Video B: <strong>{chart.valBLabel}</strong></span>
                </div>
              </div>
            ) : (
              <ResponsiveContainer width="100%" height={210}>
                <BarChart data={chart.data} margin={{ top: 6, right: 8, left: 0, bottom: 0 }}>
                  <XAxis dataKey="name" stroke="#64748B" tick={{ fill: "#475569", fontSize: 12 }} />
                  <YAxis
                    width={46}
                    stroke="#64748B"
                    tick={{ fill: "#475569", fontSize: 12 }}
                    tickFormatter={(v) => (chart.isPercent ? `${v}%` : fmtCompactTick(v))}
                  />
                  <Tooltip
                    formatter={(value) =>
                      chart.isPercent ? `${value}%` : Number(value).toLocaleString()
                    }
                    contentStyle={{
                      backgroundColor: "#FFFFFF",
                      border: "1px solid #E2E8F0",
                      borderRadius: "8px",
                      color: "#0F172A",
                      boxShadow: "0 4px 12px rgba(15, 23, 42, 0.08)",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px", color: "#475569" }} />
                  <Bar dataKey="VideoA" name="Video A" fill="#6D28D9" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="VideoB" name="Video B" fill="#0F766E" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        ))}
      </div>

      <div className="table-scroll">
        <table className="metrics-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Video A ({videoA.creator})</th>
              <th>Video B ({videoB.creator})</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Platform</td>
              <td>{videoA.platform}</td>
              <td>{videoB.platform}</td>
            </tr>
            <tr>
              <td>Followers</td>
              <td>{fmtNum(videoA.follower_count)}</td>
              <td>{fmtNum(videoB.follower_count)}</td>
            </tr>
            <tr>
              <td>Views</td>
              <td>{fmtNum(videoA.views)}</td>
              <td>{fmtNum(videoB.views)}</td>
            </tr>
            <tr>
              <td>Likes</td>
              <td>{fmtNum(videoA.likes)}</td>
              <td>{fmtNum(videoB.likes)}</td>
            </tr>
            <tr>
              <td>Comments</td>
              <td>{fmtNum(videoA.comments)}</td>
              <td>{fmtNum(videoB.comments)}</td>
            </tr>
            <tr>
              <td>Engagement Rate</td>
              <td>
                {isUnavailable(videoA.views)
                  ? "Unavailable (views restricted)"
                  : `${videoA.engagement_rate}%`}
              </td>
              <td>
                {isUnavailable(videoB.views)
                  ? "Unavailable (views restricted)"
                  : `${videoB.engagement_rate}%`}
              </td>
            </tr>
            <tr>
              <td>Hashtags</td>
              <td>{videoA.hashtags?.length || 0}</td>
              <td>{videoB.hashtags?.length || 0}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  );
}
