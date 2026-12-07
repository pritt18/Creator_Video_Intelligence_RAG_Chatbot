# Creator Video Intelligence & RAG Chatbot

A full-stack RAG analytics platform for comparing **YouTube** videos and **Instagram Reels** side by side. It extracts video metadata, computes engagement rates, pulls or transcribes timestamped speech, indexes chunks in **ChromaDB** using local **E5** embeddings, and powers a **streaming LangGraph RAG** assistant with inline chunk citations and multi-turn conversation memory.

---

## Key Capabilities

- **Cross-Platform Video Ingestion (YouTube & Instagram Reels)**
  - Extracts `title`, `creator`, `follower_count`, `views`, `likes`, `comments`, `hashtags`, `upload_date`, `duration`, and `thumbnail`.
  - Computes **Engagement Rate** dynamically: `((likes + comments) / views) * 100`.
  - Includes a public HTML meta-tag fallback for Instagram Reels when `yt-dlp` omits counts, plus an inline metrics editor (`PATCH /videos/metrics`) when a platform restricts unauthenticated metrics.
- **Fast Timestamped Transcription**
  - **Fast path:** Uses existing English captions (`json3` / `vtt`) directly when available (zero audio download or GPU compute).
  - **Fallback path:** Downloads audio into an auto-cleaned temporary directory via `yt-dlp` and transcribes with **OpenAI Whisper** (`base`) with segment timestamps.
- **Hook-Aware Chunking & Local E5 Embeddings**
  - Uses `LangChain` `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=100`) mapped back to `[MM:SS - MM:SS]` timestamps.
  - Isolates the **first 5 seconds** opening hook (`hook_text` + `is_hook=True` on Chunk 0) so hook comparisons are grounded in exact opening lines.
  - Embeds chunks locally with `intfloat/e5-small-v2` (`passage:` / `query:` prefixes, 384 dimensions) via a custom LangChain `Embeddings` adapter.
- **Streaming LangGraph RAG with Citations & Memory**
  - Balanced per-video retrieval (`video_id="A"` and `video_id="B"`) so comparative queries always inspect evidence from both videos.
  - Streams tokens over Server-Sent Events (`POST /chat/stream`) with `[Video X, Chunk #]` citations and timestamps.
  - Maintains persistent multi-turn conversation history per `thread_id` across server restarts using a custom stdlib `SQLiteCheckpointSaver` (`checkpoints.sqlite3`) with LangGraph `add_messages`.
- **Side-by-Side Workspace UI**
  - React + Vite dashboard with side-by-side video cards, quick-prompt chips, streaming chat with expandable citation previews, timestamped transcript modal, Recharts analytics, and report export.

---

## System Architecture

```text
YouTube / Instagram Reel URLs (Video A & Video B)
        │
        ▼
  yt-dlp (+ IG public meta fallback)
        ├──► Metadata + Hashtags + Engagement Rate
        └──► Captions (json3/vtt) OR Temp Audio ──► Whisper (timestamped segments)
                                                            │
                                                            ▼
                                           Hook-Aware Chunking (500 chars / 100 overlap)
                                                            │
                                                            ▼
                                           Local E5 Embeddings (intfloat/e5-small-v2)
                                                            │
                                                            ▼
                                           ChromaDB (tagged with video_id, chunk_id, timestamps)
                                                            │
        ┌───────────────────────────────────────────────────┘
        ▼
  LangGraph MemorySaver + Balanced A/B Retriever
        │
        ▼
  Gemini 2.5 Flash (SSE Token Streaming + Inline Citations)
        │
        ▼
  React Side-by-Side Cards + Streaming Chat + Recharts Dashboard
```

---

## Engineering Trade-offs & Cost/Scale Design

1. **Captions-First + Whisper Fallback**
   - Running Whisper on every video at 1,000+ videos/day is CPU/GPU-heavy and adds 15–45s latency per video. Fetching existing `json3`/`vtt` captions first drops latency to ~1s and zero compute for most YouTube videos, reserving Whisper for Reels and uncaptioned videos.
2. **Local `intfloat/e5-small-v2` Embeddings vs. Paid Embedding APIs**
   - A 384-dim E5 model runs locally in milliseconds per video with zero per-token API cost, while keeping semantic retrieval quality high when paired with `passage:`/`query:` prefixes.
3. **Chunk Size (`500` chars / `100` overlap) & Balanced A/B Retrieval**
   - Short-form videos (Reels/Shorts) typically have 300–1,500 characters of speech. `500/100` splits longer videos cleanly without fragmenting sentences in 30-second Reels, while querying top-k **per `video_id`** prevents one longer video from crowding out the other in top-k vector results.
4. **Scaling Beyond Single-Node Local Storage (10,000+ Users)**
   - **Vector DB:** Swap local `PersistentClient` ChromaDB for Qdrant or pgvector (`HNSW` index + `tenant_id`/`session_id` metadata filters).
   - **Checkpointer:** The single-node app uses `SQLiteCheckpointSaver` (`sqlite3`) so threads persist across restarts with zero external services; for multi-worker horizontal scaling, swap to `PostgresSaver` / Redis.
   - **Ingestion Queue:** Move `yt-dlp` + Whisper extraction into async background workers (Celery / BullMQ) with URL-hash caching in Redis/Postgres so duplicate popular URLs are never re-transcribed.
   - **Instagram Rate Limits:** Production workloads should use authenticated session cookies (`COOKIES_FILE`) or official Meta/Graph APIs where authorized, since unauthenticated scraping can be rate-limited or hide view/follower counts.

---

## Project Structure

```text
creator-rag-chatbot/
├── backend/
│   ├── app.py                 # FastAPI routes + SSE streaming endpoint
│   ├── ingest.py              # Single-pass ingestion, batch embedding, metric updates
│   ├── metadata.py            # YouTube & Instagram metadata + hashtag + engagement extraction
│   ├── whisper_transcript.py  # Caption-first + temp-dir Whisper timestamped transcription
│   ├── embedder.py            # LangChain E5Embeddings + timestamp-aware chunking
│   ├── chroma_db.py           # ChromaDB client + local video metadata store
│   ├── rag.py                 # Balanced A/B retrieval, prompt builder, SSE stream generator
│   ├── memory_graph.py        # LangGraph StateGraph + SQLiteCheckpointSaver checkpointer
│   ├── compare.py             # Full A/B comparison summary endpoint logic
│   ├── gemini_client.py       # Gemini API wrapper (sync + streaming)
│   ├── models.py              # Pydantic request schemas
│   ├── tests/
│   │   └── test_pipeline.py   # Automated backend unit & integration tests
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.jsx            # Main workbench & SSE client
│   │   ├── App.css
│   │   └── components/
│   │       ├── VideoCard.jsx  # Side-by-side video metadata, hook & metrics editor
│   │       ├── ChatPanel.jsx  # Streaming chat UI, quick prompts & citation previews
│   │       └── StatsChart.jsx # Recharts dashboard & comparison table
│   ├── package.json
│   └── .env.example
└── readme.md
```

---

## Local Setup

### 1. Prerequisites
- Python 3.11+
- Node.js 18+
- `ffmpeg` installed and available on `PATH` (required by Whisper for audio decoding)

### 2. Backend

```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY in backend/.env

uvicorn app:app --reload --port 8000
```

### 3. Frontend

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Open `http://localhost:5173`.

### 4. Running Tests

```bash
# Backend unit & integration tests
backend\venv\Scripts\python.exe -m unittest discover -s backend/tests -v

# Frontend production build & lint
cd frontend && npm run build && npm run lint
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | API health check |
| `GET` | `/videos` | Fetch currently indexed Video A and Video B metadata |
| `POST` | `/process-videos` | Ingest `{ "video_a_url": "...", "video_b_url": "..." }` |
| `PATCH` | `/videos/metrics` | Update manual metric overrides and recalculate engagement rate |
| `POST` | `/chat/stream` | Stream RAG answer via SSE (`sources`, `token`, `done`) |
| `POST` | `/chat` | Non-streaming RAG endpoint (`question`, `thread_id`) |
| `GET` | `/compare` | Full side-by-side comparison report |
| `GET` | `/transcript/{video_id}` | Timestamped transcript chunks for `A` or `B` |

---

## Author

**Pritam Gangurde**

- Email: pritamgangurde18@gmail.com
- LinkedIn: https://www.linkedin.com/in/pritam-gangurde-b51528249
- GitHub: https://github.com/pritt18
