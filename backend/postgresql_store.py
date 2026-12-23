import os
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Mapping, TypeVar

from dotenv import load_dotenv
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


SCHEMA_SQL = (
    """
    CREATE TABLE IF NOT EXISTS application_logs (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        level TEXT NOT NULL,
        component TEXT NOT NULL,
        event TEXT NOT NULL,
        status TEXT,
        meeting_id TEXT,
        details JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY,
        meeting_id TEXT,
        title TEXT NOT NULL,
        active BOOLEAN NOT NULL DEFAULT TRUE,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS conversation_messages (
        id TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        sources JSONB NOT NULL DEFAULT '[]'::jsonb,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS meeting_title_overrides (
        meeting_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        external_id TEXT UNIQUE,
        display_name TEXT,
        email TEXT,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS meetings (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        status TEXT,
        started_at TIMESTAMPTZ,
        source_path TEXT,
        cloudinary_public_id TEXT,
        cloudinary_url TEXT,
        r2_bucket TEXT,
        r2_object_key TEXT,
        r2_public_url TEXT,
        embedding_model TEXT,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS manual_recording_segments (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
        segment_index INTEGER NOT NULL,
        segment_start_seconds DOUBLE PRECISION NOT NULL,
        segment_end_seconds DOUBLE PRECISION NOT NULL,
        cloudinary_public_id TEXT,
        cloudinary_url TEXT,
        source_duration_seconds DOUBLE PRECISION,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        UNIQUE (meeting_id, segment_index)
    );
    """,
    """
    ALTER TABLE meetings
        ADD COLUMN IF NOT EXISTS r2_bucket TEXT,
        ADD COLUMN IF NOT EXISTS r2_object_key TEXT,
        ADD COLUMN IF NOT EXISTS r2_public_url TEXT
    """,
    """
    ALTER TABLE meetings
        ADD COLUMN IF NOT EXISTS cloudinary_public_id TEXT,
        ADD COLUMN IF NOT EXISTS cloudinary_url TEXT
    """,
    """
    CREATE TABLE IF NOT EXISTS meeting_artifacts (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
        artifact_name TEXT NOT NULL,
        artifact_kind TEXT NOT NULL,
        content_json JSONB,
        content_text TEXT,
        content_bytes BYTEA,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE (meeting_id, artifact_name)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS processing_jobs (
        id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued',
        source TEXT NOT NULL,
        payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        progress_percent INTEGER NOT NULL DEFAULT 0,
        current_stage TEXT NOT NULL DEFAULT 'queued',
        stages JSONB NOT NULL DEFAULT
            '{"diarization":"pending","clean_transcript":"pending","embeddings":"pending"}'::jsonb,
        fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
        fallback_reason TEXT,
        result JSONB,
        error TEXT,
        failed_stage TEXT,
        attempts INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 3,
        available_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        worker_id TEXT,
        lease_expires_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        CONSTRAINT processing_jobs_status_check
            CHECK (status IN ('queued', 'processing', 'completed', 'failed'))
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS processing_jobs_claim_idx
    ON processing_jobs (status, available_at, created_at);
    """,
    """
    ALTER TABLE meetings
        DROP COLUMN IF EXISTS cloudinary_thumbnail_public_id,
        DROP COLUMN IF EXISTS cloudinary_thumbnail_url
    """,
    """
    CREATE TABLE IF NOT EXISTS meeting_participants (
        meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
        user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
        speaker_id TEXT,
        display_name TEXT,
        role TEXT,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        PRIMARY KEY (meeting_id, speaker_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS transcript_segments (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
        segment_index INTEGER NOT NULL,
        passage_id TEXT,
        speaker_id TEXT,
        start_seconds DOUBLE PRECISION,
        end_seconds DOUBLE PRECISION,
        text TEXT,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        UNIQUE (meeting_id, segment_index)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS transcript_embeddings (
        segment_id BIGINT PRIMARY KEY REFERENCES transcript_segments(id) ON DELETE CASCADE,
        meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
        model_name TEXT NOT NULL,
        dimensions INTEGER NOT NULL,
        embedding BYTEA NOT NULL,
        embedding_vector REAL[],
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS meeting_transcript_state (
        meeting_id TEXT PRIMARY KEY REFERENCES meetings(id) ON DELETE CASCADE,
        transcript_stage TEXT NOT NULL
            CHECK (transcript_stage IN ('provisional', 'final')),
        source_hash TEXT,
        segment_count INTEGER NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    """,
    """
    ALTER TABLE transcript_embeddings
        ADD COLUMN IF NOT EXISTS embedding_vector REAL[]
    """,
    """
    CREATE OR REPLACE FUNCTION meeting_cosine_similarity(
        left_vector REAL[],
        right_vector REAL[]
    )
    RETURNS DOUBLE PRECISION
    LANGUAGE SQL
    IMMUTABLE
    STRICT
    AS $$
        SELECT
            CASE
                WHEN cardinality(left_vector) = 0
                  OR cardinality(left_vector) <> cardinality(right_vector)
                THEN 0.0
                ELSE
                    COALESCE(
                        (
                            SELECT SUM(
                                left_value::DOUBLE PRECISION
                                * right_value::DOUBLE PRECISION
                            )
                            FROM unnest(left_vector, right_vector)
                            WITH ORDINALITY AS pair(left_value, right_value, position)
                        )
                        /
                        NULLIF(
                            sqrt(
                                (
                                    SELECT SUM(
                                        left_value::DOUBLE PRECISION
                                        * left_value::DOUBLE PRECISION
                                    )
                                    FROM unnest(left_vector)
                                        WITH ORDINALITY AS pair(left_value, position)
                                )
                            )
                            *
                            sqrt(
                                (
                                    SELECT SUM(
                                        right_value::DOUBLE PRECISION
                                        * right_value::DOUBLE PRECISION
                                    )
                                    FROM unnest(right_vector)
                                        WITH ORDINALITY AS pair(right_value, position)
                                )
                            ),
                            0.0
                        ),
                        0.0
                    )
            END
    $$;
    """,
)


def log_event(
    level: str,
    component: str,
    event: str,
    *,
    status: str | None = None,
    meeting_id: str | None = None,
    details: Mapping | None = None,
    database_url: str = "",
) -> None:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO application_logs (
                    level, component, event, status, meeting_id, details
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    level,
                    component,
                    event,
                    status,
                    meeting_id,
                    Jsonb(details or {}),
                ),
            )


def save_conversation_state(
    conversations: Iterable[Mapping],
    active_conversation_id: str | None,
    meeting_title_overrides: Mapping,
    *,
    database_url: str = "",
) -> None:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "DELETE FROM conversation_messages",
            )
            cursor.execute(
                "DELETE FROM conversations",
            )
            cursor.execute(
                "DELETE FROM meeting_title_overrides",
            )

            for conversation in conversations:
                conversation_id = str(conversation["id"])
                cursor.execute(
                    """
                    INSERT INTO conversations (
                        id, meeting_id, title, active, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        conversation_id,
                        conversation.get("meetingId"),
                        conversation.get("title", "New conversation"),
                        conversation_id == active_conversation_id,
                        Jsonb({
                            "createdAt": conversation.get("createdAt"),
                            "updatedAt": conversation.get("updatedAt"),
                            "parentConversationId": conversation.get("parentConversationId"),
                        }),
                    ),
                )
                for index, message in enumerate(conversation.get("messages", [])):
                    cursor.execute(
                        """
                        INSERT INTO conversation_messages (
                            id, conversation_id, role, content, sources, metadata
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            f"{conversation_id}:{index}",
                            conversation_id,
                            message.get("role", "assistant"),
                            message.get("content", ""),
                            Jsonb(message.get("sources", [])),
                            Jsonb({
                                key: value
                                for key, value in message.items()
                                if key not in ("role", "content", "sources")
                            }),
                        ),
                    )

            for meeting_id, title in meeting_title_overrides.items():
                cursor.execute(
                    """
                    INSERT INTO meeting_title_overrides (meeting_id, title)
                    VALUES (%s, %s)
                    """,
                    (str(meeting_id), str(title)),
                )


def load_conversation_state(database_url: str = "") -> Mapping:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, meeting_id, title, active, metadata
                FROM conversations
                ORDER BY created_at
                """
            )
            conversation_rows = cursor.fetchall()

            conversations = []
            active_conversation_id = None
            for row in conversation_rows:
                cursor.execute(
                    """
                    SELECT id, role, content, sources, metadata
                    FROM conversation_messages
                    WHERE conversation_id = %s
                    ORDER BY created_at
                    """,
                    (row["id"],),
                )
                message_rows = cursor.fetchall()
                metadata = row["metadata"] or {}
                conversations.append({
                    "id": row["id"],
                    "meetingId": row["meeting_id"],
                    "title": row["title"],
                    "messages": [
                        {
                            "role": message["role"],
                            "content": message["content"],
                            "sources": message["sources"],
                            **(message["metadata"] or {}),
                        }
                        for message in message_rows
                    ],
                    "createdAt": metadata.get("createdAt"),
                    "updatedAt": metadata.get("updatedAt"),
                    "parentConversationId": metadata.get("parentConversationId"),
                })
                if row["active"]:
                    active_conversation_id = row["id"]

            cursor.execute(
                "SELECT meeting_id, title FROM meeting_title_overrides"
            )
            override_rows = cursor.fetchall()

    return {
        "conversations": conversations,
        "activeConversationId": active_conversation_id,
        "meetingTitleOverrides": {
            row["meeting_id"]: row["title"]
            for row in override_rows
        },
    }


REQUIRED_SCHEMA_COLUMNS = {
    "meetings": {
        "id",
        "title",
        "status",
        "cloudinary_public_id",
        "cloudinary_url",
    },
    "manual_recording_segments": {
        "meeting_id",
        "segment_index",
        "segment_start_seconds",
        "segment_end_seconds",
        "cloudinary_public_id",
        "cloudinary_url",
    },
    "processing_jobs": {
        "id",
        "owner_id",
        "status",
        "payload",
        "attempts",
        "max_attempts",
        "lease_expires_at",
    },
}
_Result = TypeVar("_Result")
INGESTION_WORKER_LOCK_KEY = 0x4D4951574F524B


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is not configured. Copy .env.example to .env "
            "and set the PostgreSQL connection URL."
        )
    return database_url


@contextmanager
def connection(database_url: str = ""):
    url = database_url or get_database_url()
    with psycopg.connect(url, row_factory=dict_row) as conn:
        yield conn


def check_database_connection(database_url: str = "") -> None:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT 1")
            cursor.fetchone()


def enqueue_processing_job(
    job_id: str,
    owner_id: str,
    source: str,
    payload: Mapping,
    *,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
    database_url: str = "",
) -> None:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO processing_jobs (
                    id, owner_id, source, payload, fallback_used,
                    fallback_reason
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    job_id,
                    owner_id,
                    source,
                    Jsonb(dict(payload)),
                    fallback_used,
                    fallback_reason,
                ),
            )


def _processing_job_data(row: Mapping | None) -> dict | None:
    if row is None:
        return None

    return {
        "job_id": row["id"],
        "status": row["status"],
        "source": row["source"],
        "progress_percent": row["progress_percent"],
        "current_stage": row["current_stage"],
        "stages": row["stages"],
        "fallback_used": row["fallback_used"],
        "fallback_reason": row["fallback_reason"],
        "result": row["result"],
        "error": row["error"],
        "failed_stage": row["failed_stage"],
        "attempts": row["attempts"],
        "created_at": row["created_at"].isoformat(),
        "updated_at": row["updated_at"].isoformat(),
    }


def get_processing_job(
    job_id: str,
    owner_id: str,
    database_url: str = "",
) -> dict | None:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, status, source, payload, progress_percent,
                       current_stage, stages, fallback_used, fallback_reason,
                       result, error, failed_stage, attempts, created_at,
                       updated_at
                FROM processing_jobs
                WHERE id = %s AND owner_id = %s
                """,
                (job_id, owner_id),
            )
            row = cursor.fetchone()
    return _processing_job_data(row)


def get_next_active_processing_job(
    owner_id: str,
    database_url: str = "",
) -> dict | None:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, status, source, payload, progress_percent,
                       current_stage, stages, fallback_used, fallback_reason,
                       result, error, failed_stage, attempts, created_at,
                       updated_at
                FROM processing_jobs
                WHERE owner_id = %s AND status IN ('queued', 'processing')
                ORDER BY created_at, id
                LIMIT 1
                """,
                (owner_id,),
            )
            row = cursor.fetchone()
    return _processing_job_data(row)


def claim_processing_job(
    worker_id: str,
    *,
    lease_seconds: int = 300,
    database_url: str = "",
) -> dict | None:
    if lease_seconds < 30:
        raise ValueError("Processing-job leases must be at least 30 seconds.")
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                WITH candidate AS (
                    SELECT id
                    FROM processing_jobs
                    WHERE attempts < max_attempts
                      AND (
                        (status = 'queued' AND available_at <= CURRENT_TIMESTAMP)
                        OR (
                            status = 'processing'
                            AND lease_expires_at <= CURRENT_TIMESTAMP
                        )
                      )
                    ORDER BY created_at, id
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                UPDATE processing_jobs AS job
                SET status = 'processing',
                    attempts = job.attempts + 1,
                    worker_id = %s,
                    lease_expires_at = CURRENT_TIMESTAMP
                        + (%s * INTERVAL '1 second'),
                    current_stage = 'audio_preparation',
                    error = NULL,
                    failed_stage = NULL,
                    updated_at = CURRENT_TIMESTAMP
                FROM candidate
                WHERE job.id = candidate.id
                RETURNING job.id, job.owner_id, job.source, job.payload,
                          job.progress_percent, job.current_stage, job.stages,
                          job.fallback_used, job.fallback_reason, job.attempts,
                          job.max_attempts
                """,
                (worker_id, lease_seconds),
            )
            return cursor.fetchone()


def update_processing_job_progress(
    job_id: str,
    worker_id: str,
    *,
    stage: str,
    stage_status: str,
    progress_percent: int,
    lease_seconds: int = 300,
    database_url: str = "",
) -> bool:
    progress = min(99, max(0, int(progress_percent)))
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE processing_jobs
                SET current_stage = %s,
                    progress_percent = GREATEST(progress_percent, %s),
                    stages = COALESCE(stages, '{}'::jsonb) || %s,
                    lease_expires_at = CURRENT_TIMESTAMP
                        + (%s * INTERVAL '1 second'),
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s AND status = 'processing' AND worker_id = %s
                """,
                (
                    stage,
                    progress,
                    Jsonb({stage: stage_status}),
                    lease_seconds,
                    job_id,
                    worker_id,
                ),
            )
            return cursor.rowcount > 0


def extend_processing_job_lease(
    job_id: str,
    worker_id: str,
    *,
    lease_seconds: int = 300,
    database_url: str = "",
) -> bool:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE processing_jobs
                SET lease_expires_at = CURRENT_TIMESTAMP
                        + (%s * INTERVAL '1 second'),
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s AND status = 'processing' AND worker_id = %s
                """,
                (lease_seconds, job_id, worker_id),
            )
            return cursor.rowcount > 0


def complete_processing_job(
    job_id: str,
    worker_id: str,
    result: Mapping,
    database_url: str = "",
) -> bool:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE processing_jobs
                SET status = 'completed',
                    current_stage = 'complete',
                    progress_percent = 100,
                    stages = jsonb_build_object(
                        'diarization', 'completed',
                        'clean_transcript', 'completed',
                        'embeddings', 'completed'
                    ),
                    result = %s,
                    error = NULL,
                    worker_id = NULL,
                    lease_expires_at = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s AND status = 'processing' AND worker_id = %s
                """,
                (Jsonb(dict(result)), job_id, worker_id),
            )
            return cursor.rowcount > 0


def retry_or_fail_processing_job(
    job_id: str,
    worker_id: str,
    *,
    error: str,
    failed_stage: str | None,
    retry_delay_seconds: int = 30,
    database_url: str = "",
) -> dict | None:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE processing_jobs
                SET status = CASE
                        WHEN attempts >= max_attempts THEN 'failed'
                        ELSE 'queued'
                    END,
                    current_stage = CASE
                        WHEN attempts >= max_attempts THEN 'failed'
                        ELSE 'queued'
                    END,
                    progress_percent = CASE
                        WHEN attempts >= max_attempts THEN progress_percent
                        ELSE 0
                    END,
                    stages = CASE
                        WHEN attempts >= max_attempts THEN stages
                        ELSE jsonb_build_object(
                            'diarization', 'pending',
                            'clean_transcript', 'pending',
                            'embeddings', 'pending'
                        )
                    END,
                    error = %s,
                    failed_stage = %s,
                    available_at = CURRENT_TIMESTAMP
                        + (%s * INTERVAL '1 second'),
                    worker_id = NULL,
                    lease_expires_at = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s AND status = 'processing' AND worker_id = %s
                RETURNING status, payload
                """,
                (
                    error,
                    failed_stage,
                    retry_delay_seconds,
                    job_id,
                    worker_id,
                ),
            )
            return cursor.fetchone()


def fail_exhausted_processing_jobs(
    database_url: str = "",
) -> list[dict]:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE processing_jobs
                SET status = 'failed',
                    current_stage = 'failed',
                    error = 'Worker lease expired after maximum attempts.',
                    worker_id = NULL,
                    lease_expires_at = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE status = 'processing'
                  AND attempts >= max_attempts
                  AND lease_expires_at <= CURRENT_TIMESTAMP
                RETURNING id, payload
                """
            )
            return cursor.fetchall()


@contextmanager
def ingestion_worker_lock(database_url: str = ""):
    url = (
        database_url
        or os.getenv("INGESTION_LOCK_DATABASE_URL", "").strip()
        or get_database_url()
    )
    conn = psycopg.connect(url, autocommit=True)
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT pg_try_advisory_lock(%s)",
                (INGESTION_WORKER_LOCK_KEY,),
            )
            acquired = bool(cursor.fetchone()[0])
        yield acquired
    finally:
        conn.close()


def _validate_required_schema_columns(conn) -> None:
    with conn.cursor() as cursor:
        cursor.execute(
            """
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = ANY(%s)
            """,
            (list(REQUIRED_SCHEMA_COLUMNS),),
        )
        actual_columns = {}
        for row in cursor.fetchall():
            actual_columns.setdefault(row["table_name"], set()).add(
                row["column_name"]
            )

    missing_columns = [
        "{}.{}".format(table_name, column_name)
        for table_name, required_columns in REQUIRED_SCHEMA_COLUMNS.items()
        for column_name in sorted(
            required_columns - actual_columns.get(table_name, set())
        )
    ]
    if missing_columns:
        raise RuntimeError(
            "PostgreSQL schema initialization did not persist required "
            "columns: {}.".format(", ".join(missing_columns))
        )


def ensure_schema(database_url: str = "") -> None:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            for statement in SCHEMA_SQL:
                cursor.execute(statement)

    with connection(database_url) as conn:
        _validate_required_schema_columns(conn)


def _run_with_schema_repair(
    operation: Callable[[], _Result],
    database_url: str,
) -> _Result:
    try:
        return operation()
    except psycopg.errors.UndefinedColumn:
        ensure_schema(database_url)
        return operation()


def upsert_meeting(
    meeting_id: str,
    title: str,
    *,
    status: str | None = None,
    source_path: str | None = None,
    cloudinary_public_id: str | None = None,
    cloudinary_url: str | None = None,
    r2_bucket: str | None = None,
    r2_object_key: str | None = None,
    r2_public_url: str | None = None,
    embedding_model: str | None = None,
    metadata: Mapping | None = None,
    database_url: str = "",
) -> None:
    statement = """
        INSERT INTO meetings (
            id, title, status, source_path, cloudinary_public_id, cloudinary_url,
            r2_bucket, r2_object_key, r2_public_url,
            embedding_model, metadata
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (id) DO UPDATE SET
            title = EXCLUDED.title,
            status = EXCLUDED.status,
            source_path = EXCLUDED.source_path,
            cloudinary_public_id = COALESCE(
                EXCLUDED.cloudinary_public_id,
                meetings.cloudinary_public_id,
                (
                    SELECT segment.cloudinary_public_id
                    FROM manual_recording_segments AS segment
                    WHERE segment.meeting_id = EXCLUDED.id
                    ORDER BY segment.segment_index
                    LIMIT 1
                )
            ),
            cloudinary_url = COALESCE(
                EXCLUDED.cloudinary_url,
                meetings.cloudinary_url,
                (
                    SELECT segment.cloudinary_url
                    FROM manual_recording_segments AS segment
                    WHERE segment.meeting_id = EXCLUDED.id
                    ORDER BY segment.segment_index
                    LIMIT 1
                )
            ),
            r2_bucket = COALESCE(EXCLUDED.r2_bucket, meetings.r2_bucket),
            r2_object_key = COALESCE(
                EXCLUDED.r2_object_key,
                meetings.r2_object_key
            ),
            r2_public_url = COALESCE(
                EXCLUDED.r2_public_url,
                meetings.r2_public_url
            ),
            embedding_model = COALESCE(
                EXCLUDED.embedding_model,
                meetings.embedding_model
            ),
            metadata = EXCLUDED.metadata,
            updated_at = CURRENT_TIMESTAMP
    """
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                statement,
                (
                    meeting_id,
                    title,
                    status,
                    source_path,
                    cloudinary_public_id,
                    cloudinary_url,
                    r2_bucket,
                    r2_object_key,
                    r2_public_url,
                    embedding_model,
                    Jsonb(metadata or {}),
                ),
            )


def mark_meeting_failed(
    meeting_id: str,
    error: str,
    stage: str | None = None,
    database_url: str = "",
) -> bool:
    failure_metadata = {"processing_error": error}
    if stage:
        failure_metadata["failure_stage"] = stage

    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE meetings
                SET status = 'failed',
                    metadata = COALESCE(metadata, '{}'::jsonb) || %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (Jsonb(failure_metadata), meeting_id),
            )
            return cursor.rowcount > 0


def get_meeting_processing_status(
    meeting_id: str,
    database_url: str = "",
) -> dict | None:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT id, title, status FROM meetings WHERE id = %s",
                (meeting_id,),
            )
            return cursor.fetchone()


def get_meeting_transcript_state(
    meeting_id: str,
    database_url: str = "",
) -> dict | None:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT m.status, s.transcript_stage, s.source_hash,
                       s.segment_count, s.updated_at
                FROM meetings AS m
                LEFT JOIN meeting_transcript_state AS s
                  ON s.meeting_id = m.id
                WHERE m.id = %s
                """,
                (meeting_id,),
            )
            return cursor.fetchone()


def mark_meeting_processing(
    meeting_id: str,
    database_url: str = "",
) -> bool:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE meetings
                SET status = 'processing',
                    metadata = COALESCE(metadata, '{}'::jsonb)
                        - 'processing_error'
                        - 'failure_stage',
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (meeting_id,),
            )
            return cursor.rowcount > 0


def mark_meetings_pending(
    meeting_ids: Iterable[str],
    database_url: str = "",
) -> int:
    ids = list(dict.fromkeys(
        meeting_id.strip()
        for meeting_id in meeting_ids
        if isinstance(meeting_id, str) and meeting_id.strip()
    ))
    if not ids:
        return 0

    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE meetings
                SET status = 'pending',
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ANY(%s)
                """,
                (ids,),
            )
            return cursor.rowcount


def clear_meeting_source_video(
    meeting_id: str,
    database_url: str = "",
) -> bool:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE meetings
                SET r2_bucket = NULL,
                    r2_object_key = NULL,
                    r2_public_url = NULL,
                    metadata = COALESCE(metadata, '{}'::jsonb)
                        || jsonb_build_object(
                            'source_video_retained', FALSE,
                            'source_video_cleanup_pending', FALSE,
                            'source_video_deleted_at_utc', CURRENT_TIMESTAMP
                        ),
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (meeting_id,),
            )
            return cursor.rowcount > 0


def mark_meeting_source_video_cleanup_pending(
    meeting_id: str,
    error: str,
    database_url: str = "",
) -> bool:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE meetings
                SET metadata = COALESCE(metadata, '{}'::jsonb)
                        || jsonb_build_object(
                            'source_video_cleanup_pending', TRUE,
                            'source_video_cleanup_error', %s,
                            'source_video_cleanup_attempted_at_utc',
                                CURRENT_TIMESTAMP
                        ),
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (error, meeting_id),
            )
            return cursor.rowcount > 0


def list_meetings_requiring_source_video_cleanup(
    database_url: str = "",
) -> list[str]:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT id
                FROM meetings
                WHERE status IN (
                    'processed',
                    'skipped_no_audio',
                    'skipped_no_speech',
                    'skipped_no_speakers',
                    'failed'
                )
                  AND (
                    metadata ->> 'source_video_cleanup_pending' = 'true'
                    OR r2_bucket IS NOT NULL
                    OR r2_object_key IS NOT NULL
                    OR COALESCE(
                        metadata ->> 'source_video_retained',
                        'true'
                    ) <> 'false'
                  )
                ORDER BY updated_at
                """
            )
            return [row["id"] for row in cursor.fetchall()]


def _list_database_meetings_once(database_url: str = "") -> list[dict]:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT m.id, m.title, m.status, m.r2_bucket, m.r2_object_key,
                       m.r2_public_url, m.cloudinary_public_id, m.cloudinary_url,
                       m.embedding_model, m.metadata, m.created_at,
                       state.transcript_stage
                FROM meetings AS m
                LEFT JOIN meeting_transcript_state AS state
                  ON state.meeting_id = m.id
                WHERE m.status = 'processed'
                   OR EXISTS (
                       SELECT 1
                       FROM transcript_segments AS transcript
                       WHERE transcript.meeting_id = m.id
                   )
                ORDER BY m.created_at DESC
                """
            )
            rows = cursor.fetchall()
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT meeting_id, count(*) AS segment_count
                FROM transcript_segments
                WHERE meeting_id = ANY(%s)
                GROUP BY meeting_id
                """,
                ([row["id"] for row in rows],),
            )
            counts = {
                row["meeting_id"]: row["segment_count"]
                for row in cursor.fetchall()
            }
            cursor.execute(
                """
                SELECT meeting_id, segment_index, segment_start_seconds,
                       segment_end_seconds, cloudinary_public_id, cloudinary_url,
                       source_duration_seconds, metadata
                FROM manual_recording_segments
                WHERE meeting_id = ANY(%s)
                ORDER BY meeting_id, segment_index
                """,
                ([row["id"] for row in rows],),
            )
            video_segments_by_meeting = {}
            for row in cursor.fetchall():
                video_segments_by_meeting.setdefault(
                    row["meeting_id"],
                    [],
                ).append({
                    "segment_index": row["segment_index"],
                    "segment_start_seconds": row["segment_start_seconds"],
                    "segment_end_seconds": row["segment_end_seconds"],
                    "cloudinary_public_id": row["cloudinary_public_id"],
                    "cloudinary_url": row["cloudinary_url"],
                    "source_duration_seconds": row["source_duration_seconds"],
                    "metadata": row["metadata"],
                })

    results = []
    for row in rows:
        segment_count = counts.get(row["id"], 0)
        results.append({
            "id": row["id"],
            "title": row["title"],
            "source": "postgresql",
            "status": row["status"],
            "status_label": (
                "Ready to chat"
                if row["status"] == "processed"
                else (
                    "Transcript ready; video processing"
                    if row["status"] == "processing"
                    else (
                        "Transcript ready; video processing failed"
                        if row["status"] == "failed"
                        else "Transcript ready; video processing pending"
                    )
                )
            ),
            "chat_available": segment_count > 0,
            "global_chat_available": segment_count > 0,
            "transcript_stage": row["transcript_stage"],
            "r2_bucket": row["r2_bucket"],
            "r2_object_key": row["r2_object_key"],
            "r2_public_url": row["r2_public_url"],
            "cloudinary_public_id": (
                None
                if row["r2_bucket"] and row["r2_object_key"]
                else row["cloudinary_public_id"] or (
                    video_segments_by_meeting.get(row["id"], [{}])[0].get(
                        "cloudinary_public_id"
                    )
                )
            ),
            "cloudinary_url": (
                None
                if row["r2_bucket"] and row["r2_object_key"]
                else row["cloudinary_url"] or (
                    video_segments_by_meeting.get(row["id"], [{}])[0].get(
                        "cloudinary_url"
                    )
                )
            ),
            "embedding_model": row["embedding_model"],
            "metadata": row["metadata"],
            "passage_count": segment_count,
            "video_segments": (
                []
                if row["r2_bucket"] and row["r2_object_key"]
                else video_segments_by_meeting.get(row["id"], [])
            ),
        })
    return results


def list_database_meetings(database_url: str = "") -> list[dict]:
    return _run_with_schema_repair(
        lambda: _list_database_meetings_once(database_url),
        database_url,
    )


def replace_manual_recording_segments(
    meeting_id: str,
    segments: Iterable[Mapping],
    database_url: str = "",
) -> None:
    segment_rows = list(segments)
    if not segment_rows:
        raise ValueError("At least one manual video segment is required.")

    normalized_rows = []
    for expected_index, segment in enumerate(segment_rows):
        segment_index = int(segment.get("segment_index", expected_index))
        segment_start = float(segment["segment_start_seconds"])
        segment_end = float(segment["segment_end_seconds"])
        cloudinary_public_id = str(
            segment.get("cloudinary_public_id") or ""
        ).strip()
        cloudinary_url = str(segment.get("cloudinary_url") or "").strip()
        if segment_index != expected_index:
            raise ValueError("Manual video segment indices must be consecutive.")
        if segment_start < 0 or segment_end <= segment_start:
            raise ValueError("Manual video segment time bounds are invalid.")
        if not cloudinary_public_id or not cloudinary_url:
            raise ValueError(
                "Each manual video segment requires Cloudinary public ID and URL."
            )
        normalized_rows.append((
            meeting_id,
            segment_index,
            segment_start,
            segment_end,
            cloudinary_public_id,
            cloudinary_url,
            float(segment.get("source_duration_seconds") or segment_end),
            Jsonb(dict(segment.get("metadata") or {})),
        ))

    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "DELETE FROM manual_recording_segments WHERE meeting_id = %s",
                (meeting_id,),
            )
            cursor.executemany(
                """
                INSERT INTO manual_recording_segments (
                    meeting_id, segment_index, segment_start_seconds,
                    segment_end_seconds, cloudinary_public_id, cloudinary_url,
                    source_duration_seconds, metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                normalized_rows,
            )
            cursor.execute(
                """
                UPDATE meetings
                SET cloudinary_public_id = %s,
                    cloudinary_url = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (
                    normalized_rows[0][4],
                    normalized_rows[0][5],
                    meeting_id,
                ),
            )


def _get_database_meeting_data_once(
    meeting_id: str,
    database_url: str = "",
) -> dict:
    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT meetings.id, meetings.title, meetings.status,
                       meetings.r2_bucket, meetings.r2_object_key,
                       meetings.r2_public_url, meetings.cloudinary_public_id,
                       meetings.cloudinary_url, meetings.embedding_model,
                       meetings.metadata, state.transcript_stage,
                       state.updated_at AS transcript_updated_at
                FROM meetings
                LEFT JOIN meeting_transcript_state AS state
                  ON state.meeting_id = meetings.id
                WHERE meetings.id = %s
                """,
                (meeting_id,),
            )
            meeting = cursor.fetchone()
            if not meeting:
                raise FileNotFoundError(f"Meeting {meeting_id} was not found.")

            cursor.execute(
                """
                SELECT ts.segment_index, ts.passage_id, ts.speaker_id,
                       ts.start_seconds, ts.end_seconds, ts.text, ts.metadata,
                       te.model_name, te.dimensions, te.embedding
                FROM transcript_segments ts
                LEFT JOIN transcript_embeddings te
                  ON te.segment_id = ts.id
                WHERE ts.meeting_id = %s
                ORDER BY ts.segment_index
                """,
                (meeting_id,),
            )
            rows = cursor.fetchall()
            cursor.execute(
                """
                SELECT segment_index, segment_start_seconds,
                       segment_end_seconds, cloudinary_public_id, cloudinary_url,
                       source_duration_seconds, metadata
                FROM manual_recording_segments
                WHERE meeting_id = %s
                ORDER BY segment_index
                """,
                (meeting_id,),
            )
            video_segments = [
                dict(row)
                for row in cursor.fetchall()
            ]

    passages = []
    vectors = []
    conversation = []
    speaker_ids = set()
    for row in rows:
        passage = dict(row["metadata"] or {})
        passage.setdefault("passage_id", row["passage_id"])
        passage.setdefault("speaker_id", row["speaker_id"])
        passage.setdefault("start", row["start_seconds"])
        passage.setdefault("end", row["end_seconds"])
        passage.setdefault("text", row["text"])
        passages.append(passage)

        for turn in passage.get("turns") or []:
            if isinstance(turn, dict):
                speaker_id = turn.get("speaker_id") or row["speaker_id"]
                if speaker_id:
                    speaker_ids.add(str(speaker_id))
                conversation.append({
                    "turn_id": turn.get("turn_id"),
                    "speaker_id": speaker_id,
                    "speaker_name": turn.get("speaker_name"),
                    "start": turn.get("start", row["start_seconds"]),
                    "end": turn.get("end", row["end_seconds"]),
                    "text": turn.get("text", row["text"]),
                })

        if row["embedding"] is not None:
            vectors.append(np.frombuffer(row["embedding"], dtype=np.float32).copy())

    embeddings = (
        np.vstack(vectors)
        if vectors
        else np.empty((0, 0), dtype=np.float32)
    )
    metadata = dict(meeting["metadata"] or {})
    metadata.setdefault("model", meeting["embedding_model"])
    metadata.setdefault("dimensions", (
        embeddings.shape[1] if embeddings.ndim == 2 else 0
    ))
    metadata.setdefault("total_embeddings", len(passages))

    meeting_data = dict(meeting)
    has_r2_video = bool(
        meeting_data.get("r2_bucket") and meeting_data.get("r2_object_key")
    )
    if has_r2_video:
        meeting_data["cloudinary_public_id"] = None
        meeting_data["cloudinary_url"] = None
        video_segments = []
    elif video_segments:
        meeting_data["cloudinary_public_id"] = (
            meeting_data.get("cloudinary_public_id")
            or video_segments[0]["cloudinary_public_id"]
        )
        meeting_data["cloudinary_url"] = (
            meeting_data.get("cloudinary_url")
            or video_segments[0]["cloudinary_url"]
        )

    return {
        "meeting": {
            **meeting_data,
            "video_segments": video_segments,
        },
        "passages": passages,
        "embeddings": embeddings,
        "conversation": conversation,
        "speaker_ids": sorted(speaker_ids),
        "metadata": metadata,
    }


def get_database_meeting_data(
    meeting_id: str,
    database_url: str = "",
) -> dict:
    return _run_with_schema_repair(
        lambda: _get_database_meeting_data_once(meeting_id, database_url),
        database_url,
    )


def search_transcript_segments(
    meeting_id: str,
    query_embedding,
    top_k: int = 5,
    *,
    database_url: str = "",
) -> list[dict]:
    query_vector = np.asarray(query_embedding, dtype=np.float32).tolist()
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    ts.id,
                    ts.meeting_id,
                    ts.segment_index,
                    ts.passage_id,
                    ts.speaker_id,
                    ts.start_seconds,
                    ts.end_seconds,
                    ts.text,
                    ts.metadata,
                    meeting_cosine_similarity(
                        te.embedding_vector,
                        %s::REAL[]
                    ) AS similarity
                FROM transcript_segments ts
                JOIN transcript_embeddings te
                  ON te.segment_id = ts.id
                WHERE ts.meeting_id = %s
                  AND te.embedding_vector IS NOT NULL
                ORDER BY similarity DESC
                LIMIT %s
                """,
                (query_vector, meeting_id, top_k),
            )
            rows = cursor.fetchall()

    return [
        {
            "id": row["id"],
            "meeting_id": row["meeting_id"],
            "segment_index": row["segment_index"],
            "passage_id": row["passage_id"],
            "speaker_id": row["speaker_id"],
            "start": row["start_seconds"],
            "end": row["end_seconds"],
            "timestamp": row["start_seconds"],
            "text": row["text"],
            "metadata": row["metadata"],
            "similarity": float(row["similarity"]),
        }
        for row in rows
    ]


def replace_transcript_segments(
    meeting_id: str,
    passages: Iterable[Mapping],
    *,
    embeddings=None,
    model_name: str | None = None,
    transcript_stage: str = "final",
    source_hash: str | None = None,
    meeting_title: str | None = None,
    database_url: str = "",
) -> int:
    if transcript_stage not in {"provisional", "final"}:
        raise ValueError("transcript_stage must be 'provisional' or 'final'.")
    if transcript_stage == "provisional" and not source_hash:
        raise ValueError("source_hash is required for a provisional transcript.")
    if transcript_stage == "provisional" and not meeting_title:
        raise ValueError("meeting_title is required for a provisional transcript.")
    passage_rows = list(passages)
    dimensions = None
    if embeddings is not None:
        if len(passage_rows) != len(embeddings):
            raise ValueError("Passage count and embedding count do not match.")
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array.")
        dimensions = int(embeddings.shape[1])
        if not model_name:
            raise ValueError("model_name is required when embeddings are provided.")

    with connection(database_url) as conn:
        with conn.cursor() as cursor:
            if transcript_stage == "provisional":
                cursor.execute(
                    """
                    INSERT INTO meetings (
                        id, title, status, embedding_model, metadata
                    )
                    VALUES (%s, %s, 'transcript_ready', %s, %s)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    (
                        meeting_id,
                        meeting_title,
                        model_name,
                        Jsonb({"transcript_stage": "provisional"}),
                    ),
                )
            cursor.execute(
                "SELECT status FROM meetings WHERE id = %s FOR UPDATE",
                (meeting_id,),
            )
            meeting = cursor.fetchone()
            if meeting is None:
                raise ValueError(
                    "Meeting must be stored before its transcript can be replaced."
                )
            cursor.execute(
                """
                SELECT transcript_stage, source_hash
                FROM meeting_transcript_state
                WHERE meeting_id = %s
                """,
                (meeting_id,),
            )
            existing_state = cursor.fetchone()
            if transcript_stage == "provisional" and (
                (
                    existing_state
                    and existing_state["transcript_stage"] == "final"
                )
                or (
                    existing_state
                    and existing_state["source_hash"] == source_hash
                )
                or (
                    existing_state is None
                    and meeting["status"] == "processed"
                )
            ):
                cursor.execute(
                    """
                    SELECT COUNT(*) AS segment_count
                    FROM transcript_segments
                    WHERE meeting_id = %s
                    """,
                    (meeting_id,),
                )
                return cursor.fetchone()["segment_count"]

            if transcript_stage == "provisional":
                cursor.execute(
                    """
                    UPDATE meetings
                    SET title = %s,
                        status = 'transcript_ready',
                        embedding_model = %s,
                        metadata = COALESCE(metadata, '{}'::jsonb)
                            || %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = %s
                    """,
                    (
                        meeting_title,
                        model_name,
                        Jsonb({"transcript_stage": "provisional"}),
                        meeting_id,
                    ),
                )

            cursor.execute(
                "DELETE FROM transcript_segments WHERE meeting_id = %s",
                (meeting_id,),
            )
            inserted = 0
            for index, passage in enumerate(passage_rows):
                cursor.execute(
                    """
                    INSERT INTO transcript_segments (
                        meeting_id, segment_index, passage_id, speaker_id,
                        start_seconds, end_seconds, text, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        meeting_id,
                        index,
                        passage.get("passage_id"),
                        passage.get("speaker_id")
                        or passage.get("speaker")
                        or None,
                        passage.get("start"),
                        passage.get("end"),
                        passage.get("text"),
                        Jsonb(passage),
                    ),
                )
                segment_id = cursor.fetchone()["id"]

                if embeddings is not None:
                    cursor.execute(
                        """
                        INSERT INTO transcript_embeddings (
                            segment_id, meeting_id, model_name,
                            dimensions, embedding, embedding_vector, metadata
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            segment_id,
                            meeting_id,
                            model_name,
                            dimensions,
                            embeddings[index].astype("float32").tobytes(),
                            embeddings[index].astype("float32").tolist(),
                            Jsonb({"index": index}),
                        ),
                    )
                inserted += 1
            cursor.execute(
                """
                INSERT INTO meeting_transcript_state (
                    meeting_id, transcript_stage, source_hash, segment_count,
                    updated_at
                )
                VALUES (%s, %s, %s, %s, CURRENT_TIMESTAMP)
                ON CONFLICT (meeting_id) DO UPDATE SET
                    transcript_stage = EXCLUDED.transcript_stage,
                    source_hash = EXCLUDED.source_hash,
                    segment_count = EXCLUDED.segment_count,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (meeting_id, transcript_stage, source_hash, inserted),
            )
    return inserted
