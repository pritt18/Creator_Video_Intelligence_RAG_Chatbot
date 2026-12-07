import sqlite3
import threading
from typing import Annotated, Any, Iterator, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from chroma_db import CHROMA_DIR


class SQLiteCheckpointSaver(MemorySaver):
    """Thread-safe persistent LangGraph checkpointer backed by stdlib sqlite3."""

    def __init__(self, db_path: str | None = None) -> None:
        super().__init__()
        self._db_path = db_path or str(CHROMA_DIR / "checkpoints.sqlite3")
        self._lock = threading.RLock()
        self._init_db()
        self._load_all()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    checkpoint_type TEXT NOT NULL,
                    checkpoint_data BLOB NOT NULL,
                    metadata_type TEXT NOT NULL,
                    metadata_data BLOB NOT NULL,
                    parent_checkpoint_id TEXT,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoint_blobs (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    version TEXT NOT NULL,
                    blob_type TEXT NOT NULL,
                    blob_data BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoint_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    write_idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    val_type TEXT NOT NULL,
                    val_data BLOB NOT NULL,
                    task_path TEXT NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, write_idx)
                )
                """
            )
            conn.commit()

    def _load_all(self) -> None:
        with self._lock, self._connect() as conn:
            for (
                thread_id,
                ns,
                cid,
                c_type,
                c_data,
                m_type,
                m_data,
                parent_cid,
            ) in conn.execute(
                "SELECT thread_id, checkpoint_ns, checkpoint_id, checkpoint_type, checkpoint_data, metadata_type, metadata_data, parent_checkpoint_id FROM checkpoints"
            ):
                if c_type and c_data is not None and m_type and m_data is not None:
                    self.storage[thread_id][ns][cid] = (
                        (c_type, bytes(c_data)),
                        (m_type, bytes(m_data)),
                        parent_cid,
                    )

            for thread_id, ns, channel, version, b_type, b_data in conn.execute(
                "SELECT thread_id, checkpoint_ns, channel, version, blob_type, blob_data FROM checkpoint_blobs"
            ):
                if b_type and b_data is not None:
                    self.blobs[(thread_id, ns, channel, version)] = (b_type, bytes(b_data))

            for (
                thread_id,
                ns,
                cid,
                task_id,
                write_idx,
                channel,
                v_type,
                v_data,
                task_path,
            ) in conn.execute(
                "SELECT thread_id, checkpoint_ns, checkpoint_id, task_id, write_idx, channel, val_type, val_data, task_path FROM checkpoint_writes"
            ):
                if v_type and v_data is not None:
                    self.writes[(thread_id, ns, cid)][(task_id, write_idx)] = (
                        task_id,
                        channel,
                        (v_type, bytes(v_data)),
                        task_path,
                    )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        with self._lock:
            return super().get_tuple(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        with self._lock:
            items = list(super().list(config, filter=filter, before=before, limit=limit))
        yield from items

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        with self._lock:
            result_cfg = super().put(config, checkpoint, metadata, new_versions)
            thread_id = config["configurable"]["thread_id"]
            ns = config["configurable"].get("checkpoint_ns", "")
            cid = checkpoint["id"]
            c_typed, m_typed, parent_cid = self.storage[thread_id][ns][cid]

            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoints
                    (thread_id, checkpoint_ns, checkpoint_id, checkpoint_type, checkpoint_data, metadata_type, metadata_data, parent_checkpoint_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        ns,
                        cid,
                        c_typed[0],
                        c_typed[1],
                        m_typed[0],
                        m_typed[1],
                        parent_cid,
                    ),
                )
                for k, v in new_versions.items():
                    b_type, b_data = self.blobs[(thread_id, ns, k, v)]
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO checkpoint_blobs
                        (thread_id, checkpoint_ns, channel, version, blob_type, blob_data)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (thread_id, ns, k, str(v), b_type, b_data),
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            return result_cfg

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        with self._lock:
            thread_id = config["configurable"]["thread_id"]
            ns = config["configurable"].get("checkpoint_ns", "")
            cid = config["configurable"]["checkpoint_id"]
            before_keys = set(self.writes.get((thread_id, ns, cid), {}).keys())
            super().put_writes(config, writes, task_id, task_path)
            outer = self.writes.get((thread_id, ns, cid), {})
            new_keys = [k for k in outer.keys() if k not in before_keys]
            if not new_keys:
                return

            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                for key in new_keys:
                    wt_id, channel, val_typed, w_path = outer[key]
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO checkpoint_writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, write_idx, channel, val_type, val_data, task_path)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            thread_id,
                            ns,
                            cid,
                            wt_id,
                            int(key[1]),
                            channel,
                            val_typed[0],
                            val_typed[1],
                            w_path,
                        ),
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def delete_thread(self, thread_id: str) -> None:
        with self._lock:
            super().delete_thread(thread_id)
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
                conn.execute("DELETE FROM checkpoint_blobs WHERE thread_id = ?", (thread_id,))
                conn.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_id,))
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    last_sources: list[dict[str, Any]]


memory = SQLiteCheckpointSaver()


def _record_node(state: ChatState) -> dict[str, Any]:
    return {}


builder = StateGraph(ChatState)
builder.add_node("record_turn", _record_node)
builder.add_edge(START, "record_turn")
builder.add_edge("record_turn", END)

graph = builder.compile(checkpointer=memory)
