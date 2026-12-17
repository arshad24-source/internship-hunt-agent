"""LangGraph checkpointer setup.

Real runs use Postgres (paused graphs survive restarts, and approval can happen from another
process). Tests use the in-memory saver. Either way, only our own state types are allowed to be
deserialized from checkpoints (LangGraph is moving to block unregistered types).
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

_STATE_TYPES = [
    ("agent.schemas", name)
    for name in (
        "EmailRecord", "GoldLabels", "Classification", "Extraction", "NormalizedFields", "Plan",
        "Draft", "Label", "EdgeCase", "DraftKind", "ToolChoice", "ReviewReason",
    )
] + [("agent.llm", "LLMUsage")]  # fmt: skip


def serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=_STATE_TYPES)


def memory_checkpointer() -> InMemorySaver:
    return InMemorySaver(serde=serializer())


def postgres_checkpointer(database_url: str):
    """Open a Postgres checkpointer. Caller owns the returned connection's lifetime."""
    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row

    dsn = database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    conn = psycopg.connect(dsn, autocommit=True, prepare_threshold=0, row_factory=dict_row)
    saver = PostgresSaver(conn, serde=serializer())
    saver.setup()  # idempotent: creates LangGraph's own checkpoint tables
    return saver, conn
