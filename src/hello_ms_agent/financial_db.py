from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from hello_ms_agent.config import DB_PATH


@dataclass
class StatementSummary:
    filename: str
    source: str
    page_count: int
    statement_date: str | None
    payment_due_date: str | None
    current_balance: float | None
    minimum_payment: float | None
    previous_balance: float | None
    credit_limit: float | None
    rewards_points: str | None


@dataclass
class TransactionRow:
    id: int
    filename: str
    page: int
    section: str
    txn_date: str
    description: str
    amount: float | None
    amount_raw: str
    currency: str


@dataclass
class TextChunkRow:
    id: int
    filename: str
    page: int
    section: str
    chunk_index: int
    content: str
    chroma_id: str


class FinancialDatabase:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY,
                source TEXT NOT NULL UNIQUE,
                filename TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                page_count INTEGER,
                statement_date TEXT,
                payment_due_date TEXT,
                current_balance REAL,
                minimum_payment REAL,
                previous_balance REAL,
                credit_limit REAL,
                rewards_points TEXT,
                ingested_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY,
                document_id INTEGER NOT NULL,
                page INTEGER,
                section TEXT,
                txn_date TEXT,
                description TEXT NOT NULL,
                amount REAL,
                amount_raw TEXT,
                currency TEXT DEFAULT 'SGD',
                row_index INTEGER,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS text_chunks (
                id INTEGER PRIMARY KEY,
                document_id INTEGER NOT NULL,
                page INTEGER,
                section TEXT,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                chroma_id TEXT NOT NULL UNIQUE,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS transactions_fts USING fts5(
                description,
                amount_raw,
                txn_date,
                content='transactions',
                content_rowid='id'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS text_chunks_fts USING fts5(
                content,
                section,
                content='text_chunks',
                content_rowid='id'
            );
            """
        )
        self._conn.commit()

    def reset(self) -> None:
        self._conn.executescript(
            """
            DELETE FROM transactions_fts;
            DELETE FROM text_chunks_fts;
            DELETE FROM transactions;
            DELETE FROM text_chunks;
            DELETE FROM documents;
            """
        )
        self._conn.commit()

    def get_document_by_source(self, source: str) -> sqlite3.Row | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE source = ?", (source,)
        ).fetchone()
        return row

    def delete_document(self, source: str) -> None:
        document = self.get_document_by_source(source)
        if document is None:
            return

        document_id = int(document["id"])
        txn_ids = self._conn.execute(
            "SELECT id FROM transactions WHERE document_id = ?", (document_id,)
        ).fetchall()
        chunk_ids = self._conn.execute(
            "SELECT id FROM text_chunks WHERE document_id = ?", (document_id,)
        ).fetchall()

        for row in txn_ids:
            self._conn.execute(
                "DELETE FROM transactions_fts WHERE rowid = ?", (row["id"],)
            )
        for row in chunk_ids:
            self._conn.execute(
                "DELETE FROM text_chunks_fts WHERE rowid = ?", (row["id"],)
            )

        self._conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        self._conn.commit()

    def insert_document(
        self,
        *,
        source: str,
        filename: str,
        fingerprint: str,
        page_count: int,
        summary: StatementSummary,
    ) -> int:
        ingested_at = datetime.now(UTC).isoformat()
        cursor = self._conn.execute(
            """
            INSERT INTO documents (
                source, filename, fingerprint, page_count,
                statement_date, payment_due_date, current_balance,
                minimum_payment, previous_balance, credit_limit,
                rewards_points, ingested_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source,
                filename,
                fingerprint,
                page_count,
                summary.statement_date,
                summary.payment_due_date,
                summary.current_balance,
                summary.minimum_payment,
                summary.previous_balance,
                summary.credit_limit,
                summary.rewards_points,
                ingested_at,
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    def insert_transactions(
        self,
        document_id: int,
        rows: list[dict[str, object]],
    ) -> int:
        inserted = 0
        for row in rows:
            cursor = self._conn.execute(
                """
                INSERT INTO transactions (
                    document_id, page, section, txn_date, description,
                    amount, amount_raw, currency, row_index
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    row.get("page"),
                    row.get("section"),
                    row.get("txn_date"),
                    row.get("description"),
                    row.get("amount"),
                    row.get("amount_raw"),
                    row.get("currency", "SGD"),
                    row.get("row_index"),
                ),
            )
            txn_id = int(cursor.lastrowid)
            self._conn.execute(
                """
                INSERT INTO transactions_fts (rowid, description, amount_raw, txn_date)
                VALUES (?, ?, ?, ?)
                """,
                (
                    txn_id,
                    row.get("description"),
                    row.get("amount_raw"),
                    row.get("txn_date"),
                ),
            )
            inserted += 1
        self._conn.commit()
        return inserted

    def insert_text_chunks(
        self,
        document_id: int,
        chunks: list[dict[str, object]],
    ) -> int:
        inserted = 0
        for chunk in chunks:
            cursor = self._conn.execute(
                """
                INSERT INTO text_chunks (
                    document_id, page, section, chunk_index, content, chroma_id
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    chunk.get("page"),
                    chunk.get("section"),
                    chunk.get("chunk_index"),
                    chunk.get("content"),
                    chunk.get("chroma_id"),
                ),
            )
            chunk_id = int(cursor.lastrowid)
            self._conn.execute(
                """
                INSERT INTO text_chunks_fts (rowid, content, section)
                VALUES (?, ?, ?)
                """,
                (chunk_id, chunk.get("content"), chunk.get("section")),
            )
            inserted += 1
        self._conn.commit()
        return inserted

    def transaction_count(self, filename: str | None = None) -> int:
        if filename:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS count
                FROM transactions t
                JOIN documents d ON d.id = t.document_id
                WHERE d.filename = ?
                """,
                (filename,),
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) AS count FROM transactions").fetchone()
        return int(row["count"]) if row else 0

    def list_transactions(
        self,
        *,
        filename: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        search: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[TransactionRow], int]:
        clauses: list[str] = []
        params: list[object] = []

        if filename:
            clauses.append("d.filename = ?")
            params.append(filename)
        if date_from:
            clauses.append("t.txn_date >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("t.txn_date <= ?")
            params.append(date_to)
        if search:
            clauses.append("(t.description LIKE ? OR t.amount_raw LIKE ? OR t.txn_date LIKE ?)")
            pattern = f"%{search}%"
            params.extend([pattern, pattern, pattern])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        count_row = self._conn.execute(
            f"""
            SELECT COUNT(*) AS count
            FROM transactions t
            JOIN documents d ON d.id = t.document_id
            {where_sql}
            """,
            params,
        ).fetchone()
        total = int(count_row["count"]) if count_row else 0

        rows = self._conn.execute(
            f"""
            SELECT t.id, d.filename, t.page, t.section, t.txn_date, t.description,
                   t.amount, t.amount_raw, t.currency
            FROM transactions t
            JOIN documents d ON d.id = t.document_id
            {where_sql}
            ORDER BY t.page, t.row_index, t.id
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

        return [_transaction_from_row(row) for row in rows], total

    def search_transactions_fts(self, query: str, limit: int = 10) -> list[TransactionRow]:
        safe_query = _fts_query(query)
        if not safe_query:
            return []

        rows = self._conn.execute(
            """
            SELECT t.id, d.filename, t.page, t.section, t.txn_date, t.description,
                   t.amount, t.amount_raw, t.currency,
                   bm25(transactions_fts) AS rank
            FROM transactions_fts
            JOIN transactions t ON t.id = transactions_fts.rowid
            JOIN documents d ON d.id = t.document_id
            WHERE transactions_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (safe_query, limit),
        ).fetchall()
        return [_transaction_from_row(row) for row in rows]

    def search_chunks_fts(self, query: str, limit: int = 10) -> list[TextChunkRow]:
        safe_query = _fts_query(query)
        if not safe_query:
            return []

        rows = self._conn.execute(
            """
            SELECT c.id, d.filename, c.page, c.section, c.chunk_index, c.content, c.chroma_id,
                   bm25(text_chunks_fts) AS rank
            FROM text_chunks_fts
            JOIN text_chunks c ON c.id = text_chunks_fts.rowid
            JOIN documents d ON d.id = c.document_id
            WHERE text_chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (safe_query, limit),
        ).fetchall()
        return [_chunk_from_row(row) for row in rows]

    def get_chunk_by_chroma_id(self, chroma_id: str) -> TextChunkRow | None:
        row = self._conn.execute(
            """
            SELECT c.id, d.filename, c.page, c.section, c.chunk_index, c.content, c.chroma_id
            FROM text_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.chroma_id = ?
            """,
            (chroma_id,),
        ).fetchone()
        return _chunk_from_row(row) if row else None

    def get_summaries(self, filename: str | None = None) -> list[StatementSummary]:
        if filename:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE filename = ?", (filename,)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM documents ORDER BY filename").fetchall()
        return [_summary_from_row(row) for row in rows]

    def sum_transaction_amounts(self, filename: str | None = None) -> float:
        if filename:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(t.amount), 0) AS total
                FROM transactions t
                JOIN documents d ON d.id = t.document_id
                WHERE d.filename = ? AND t.amount IS NOT NULL
                """,
                (filename,),
            ).fetchone()
        else:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(amount), 0) AS total
                FROM transactions WHERE amount IS NOT NULL
                """
            ).fetchone()
        return float(row["total"]) if row else 0.0


def _transaction_from_row(row: sqlite3.Row) -> TransactionRow:
    return TransactionRow(
        id=int(row["id"]),
        filename=str(row["filename"]),
        page=int(row["page"] or 0),
        section=str(row["section"] or ""),
        txn_date=str(row["txn_date"] or ""),
        description=str(row["description"]),
        amount=float(row["amount"]) if row["amount"] is not None else None,
        amount_raw=str(row["amount_raw"] or ""),
        currency=str(row["currency"] or "SGD"),
    )


def _chunk_from_row(row: sqlite3.Row) -> TextChunkRow:
    return TextChunkRow(
        id=int(row["id"]),
        filename=str(row["filename"]),
        page=int(row["page"] or 0),
        section=str(row["section"] or ""),
        chunk_index=int(row["chunk_index"]),
        content=str(row["content"]),
        chroma_id=str(row["chroma_id"]),
    )


def _fts_query(query: str) -> str:
    terms = []
    for part in query.split():
        cleaned = "".join(ch for ch in part if ch.isalnum() or ch in {".", "-", "_"})
        if cleaned:
            terms.append(f'"{cleaned}"')
    return " OR ".join(terms)


def _summary_from_row(row: sqlite3.Row) -> StatementSummary:
    return StatementSummary(
        filename=str(row["filename"]),
        source=str(row["source"]),
        page_count=int(row["page_count"] or 0),
        statement_date=row["statement_date"],
        payment_due_date=row["payment_due_date"],
        current_balance=float(row["current_balance"]) if row["current_balance"] is not None else None,
        minimum_payment=float(row["minimum_payment"]) if row["minimum_payment"] is not None else None,
        previous_balance=float(row["previous_balance"]) if row["previous_balance"] is not None else None,
        credit_limit=float(row["credit_limit"]) if row["credit_limit"] is not None else None,
        rewards_points=row["rewards_points"],
    )
