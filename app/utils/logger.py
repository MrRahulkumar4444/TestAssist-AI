"""Structured logging with secret redaction and SQLite-backed observability store."""

import json
import logging
import re
import sqlite3
import threading
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from app.config import get_settings


class SecretRedactionFilter(logging.Filter):
    """Logging filter that masks potential API keys and bearer tokens."""

    _PATTERNS = (
        re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
        re.compile(r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE),
        re.compile(r"(api[_-]?key\s*[=:]\s*['\"]?)([^'\"\s]+)", re.IGNORECASE),
    )

    def __init__(self, extra_secrets: list[str] | None = None) -> None:
        super().__init__()
        self._extra_secrets = [s for s in (extra_secrets or []) if s]

    def _redact(self, text: str) -> str:
        redacted = text
        for secret in self._extra_secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "***REDACTED***")
        redacted = self._PATTERNS[0].sub("***REDACTED_KEY***", redacted)
        redacted = self._PATTERNS[1].sub("Bearer ***REDACTED***", redacted)
        redacted = self._PATTERNS[2].sub(r"\1***REDACTED***", redacted)
        return redacted

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self._redact(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: (self._redact(v) if isinstance(v, str) else v)
                    for k, v in record.args.items()
                }
        return True


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger with console and rotating file handlers."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    settings = get_settings()
    settings.ensure_directories()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    secrets: list[str] = []
    if settings.has_gemini_key() and settings.gemini_api_key is not None:
        secrets.append(settings.gemini_api_key.get_secret_value())

    redaction_filter = SecretRedactionFilter(extra_secrets=secrets)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(redaction_filter)
    logger.addHandler(console_handler)

    log_file = settings.log_dir / "techassist.log"
    file_handler = RotatingFileHandler(
        log_file, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redaction_filter)
    logger.addHandler(file_handler)

    return logger


class ObservabilityStore:
    """Thread-safe SQLite store for query telemetry, ingestion activity, and feedback."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT UNIQUE NOT NULL,
                    timestamp TEXT NOT NULL,
                    query_preview TEXT NOT NULL,
                    rewritten_query TEXT NOT NULL,
                    processing_time_ms REAL NOT NULL,
                    retrieval_time_ms REAL NOT NULL,
                    generation_time_ms REAL NOT NULL,
                    retrieved_doc_ids TEXT NOT NULL,
                    top_score REAL NOT NULL,
                    abstained INTEGER NOT NULL,
                    llm_mode TEXT NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    error TEXT
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS ingestion_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    message TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT NOT NULL,
                    rating TEXT NOT NULL,
                    comment TEXT,
                    timestamp TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def record_query(
        self,
        *,
        query_id: str,
        query_preview: str,
        rewritten_query: str,
        processing_time_ms: float,
        retrieval_time_ms: float,
        generation_time_ms: float,
        retrieved_doc_ids: list[str],
        top_score: float,
        abstained: bool,
        llm_mode: str,
        cache_hit: bool,
        error: str | None = None,
    ) -> None:
        safe_preview = query_preview[:180]
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO query_logs (
                    query_id, timestamp, query_preview, rewritten_query,
                    processing_time_ms, retrieval_time_ms, generation_time_ms,
                    retrieved_doc_ids, top_score, abstained, llm_mode, cache_hit, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_id,
                    self._now_iso(),
                    safe_preview,
                    rewritten_query[:240],
                    round(processing_time_ms, 2),
                    round(retrieval_time_ms, 2),
                    round(generation_time_ms, 2),
                    json.dumps(retrieved_doc_ids),
                    round(top_score, 4),
                    int(abstained),
                    llm_mode,
                    int(cache_hit),
                    error,
                ),
            )
            self._conn.commit()

    def record_ingestion(
        self,
        *,
        filename: str,
        file_type: str,
        status: str,
        chunk_count: int,
        message: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO ingestion_logs (
                    timestamp, filename, file_type, status, chunk_count, message
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (self._now_iso(), filename, file_type, status, chunk_count, message),
            )
            self._conn.commit()

    def record_feedback(
        self, *, query_id: str, rating: str, comment: str | None = None
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO feedback (query_id, rating, comment, timestamp)
                VALUES (?, ?, ?, ?)
                """,
                (query_id, rating, comment, self._now_iso()),
            )
            self._conn.commit()

    def get_summary(self, limit: int = 20) -> dict[str, Any]:
        with self._lock:
            cur = self._conn.cursor()
            agg = cur.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    COALESCE(SUM(abstained), 0) AS abstained_queries,
                    COALESCE(AVG(processing_time_ms), 0.0) AS avg_processing_time_ms,
                    COALESCE(AVG(retrieval_time_ms), 0.0) AS avg_retrieval_time_ms,
                    COALESCE(AVG(generation_time_ms), 0.0) AS avg_generation_time_ms,
                    COALESCE(AVG(cache_hit), 0.0) AS cache_hit_rate
                FROM query_logs
                """
            ).fetchone()

            fb_rows = cur.execute(
                "SELECT rating, COUNT(*) AS cnt FROM feedback GROUP BY rating"
            ).fetchall()
            fb_counts = {row["rating"]: row["cnt"] for row in fb_rows}

            recent_q_rows = cur.execute(
                """
                SELECT * FROM query_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            recent_ing_rows = cur.execute(
                """
                SELECT * FROM ingestion_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        recent_queries = [
            {
                "query_id": r["query_id"],
                "timestamp": r["timestamp"],
                "query_preview": r["query_preview"],
                "rewritten_query": r["rewritten_query"],
                "processing_time_ms": r["processing_time_ms"],
                "retrieval_time_ms": r["retrieval_time_ms"],
                "generation_time_ms": r["generation_time_ms"],
                "retrieved_doc_ids": json.loads(r["retrieved_doc_ids"]),
                "top_score": r["top_score"],
                "abstained": bool(r["abstained"]),
                "llm_mode": r["llm_mode"],
                "cache_hit": bool(r["cache_hit"]),
                "error": r["error"],
            }
            for r in recent_q_rows
        ]

        recent_ingestion = [
            {
                "timestamp": r["timestamp"],
                "filename": r["filename"],
                "file_type": r["file_type"],
                "status": r["status"],
                "chunk_count": r["chunk_count"],
                "message": r["message"],
            }
            for r in recent_ing_rows
        ]

        return {
            "total_queries": int(agg["total_queries"]),
            "abstained_queries": int(agg["abstained_queries"]),
            "avg_processing_time_ms": round(float(agg["avg_processing_time_ms"]), 2),
            "avg_retrieval_time_ms": round(float(agg["avg_retrieval_time_ms"]), 2),
            "avg_generation_time_ms": round(float(agg["avg_generation_time_ms"]), 2),
            "cache_hit_rate": round(float(agg["cache_hit_rate"]), 4),
            "helpful_count": int(fb_counts.get("helpful", 0)),
            "not_helpful_count": int(fb_counts.get("not_helpful", 0)),
            "recent_queries": recent_queries,
            "recent_ingestion_activity": recent_ingestion,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
