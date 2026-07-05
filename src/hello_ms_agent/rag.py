from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import chromadb
from chromadb.utils import embedding_functions

from hello_ms_agent.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    DOCUMENTS_DIR,
    EMBEDDING_MODEL,
    SUPPORTED_EXTENSIONS,
)
from hello_ms_agent.financial_db import FinancialDatabase, StatementSummary, TransactionRow
from hello_ms_agent.financial_extract import FinancialExtractor
from hello_ms_agent.financial_reconcile import ReconciliationReport, reconcile_statement


@dataclass
class SearchHit:
    filename: str
    page: int
    section: str
    text: str
    score: float
    source_type: str
    citation: str


class DocumentStore:
    def __init__(
        self,
        documents_dir: Path = DOCUMENTS_DIR,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.documents_dir = documents_dir
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name
        self._extractor = FinancialExtractor()
        self._db = FinancialDatabase()
        self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embedding_fn,
            metadata={"embedding_model": EMBEDDING_MODEL},
        )
        self._last_reconciliation: list[ReconciliationReport] = []

    @property
    def chunk_count(self) -> int:
        return self._collection.count()

    @property
    def transaction_count(self) -> int:
        return self._db.transaction_count()

    @property
    def reconciliation_reports(self) -> list[ReconciliationReport]:
        return self._last_reconciliation

    def reset(self) -> None:
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            metadata={"embedding_model": EMBEDDING_MODEL},
        )
        self._db.reset()
        self._last_reconciliation = []

    def _discover_files(self) -> list[Path]:
        if not self.documents_dir.exists():
            return []

        return sorted(
            path
            for path in self.documents_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    def _file_fingerprint(self, file_path: Path) -> str:
        stat = file_path.stat()
        payload = f"{file_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _remove_file_chunks(self, source: str) -> None:
        existing = self._collection.get(where={"source": source})
        if existing["ids"]:
            self._collection.delete(ids=existing["ids"])

    def ingest(self, force: bool = False) -> dict[str, int]:
        if force:
            self.reset()

        stats = {
            "files_processed": 0,
            "files_skipped": 0,
            "chunks_added": 0,
            "transactions_added": 0,
        }
        self._last_reconciliation = []

        for file_path in self._discover_files():
            source = str(file_path.resolve())
            fingerprint = self._file_fingerprint(file_path)
            existing = self._db.get_document_by_source(source)

            if (
                not force
                and existing is not None
                and existing["fingerprint"] == fingerprint
            ):
                stats["files_skipped"] += 1
                continue

            extracted = self._extractor.extract(
                str(file_path),
                source=source,
                filename=file_path.name,
                fingerprint=fingerprint,
            )
            if not extracted.chunks and not extracted.transactions:
                stats["files_skipped"] += 1
                continue

            self._remove_file_chunks(source)
            self._db.delete_document(source)

            document_id = self._db.insert_document(
                source=source,
                filename=file_path.name,
                fingerprint=fingerprint,
                page_count=extracted.page_count,
                summary=extracted.summary,
            )

            if extracted.transactions:
                stats["transactions_added"] += self._db.insert_transactions(
                    document_id,
                    extracted.transactions,
                )

            if extracted.chunks:
                self._db.insert_text_chunks(document_id, extracted.chunks)
                self._collection.add(
                    ids=[str(chunk["chroma_id"]) for chunk in extracted.chunks],
                    documents=[str(chunk["content"]) for chunk in extracted.chunks],
                    metadatas=[
                        {
                            "source": source,
                            "filename": file_path.name,
                            "page": int(chunk["page"]),
                            "section": str(chunk["section"]),
                            "chunk_index": int(chunk["chunk_index"]),
                            "fingerprint": fingerprint,
                        }
                        for chunk in extracted.chunks
                    ],
                )
                stats["chunks_added"] += len(extracted.chunks)

            report = reconcile_statement(extracted.summary, extracted.transactions)
            self._last_reconciliation.append(report)
            stats["files_processed"] += 1

        return stats

    def hybrid_search(self, query: str, n_results: int = 8) -> list[SearchHit]:
        hits: dict[str, SearchHit] = {}

        if self._collection.count() > 0:
            semantic = self._collection.query(
                query_texts=[query],
                n_results=min(n_results, self._collection.count()),
            )
            documents = semantic.get("documents", [[]])[0]
            metadatas = semantic.get("metadatas", [[]])[0]
            distances = semantic.get("distances", [[]])[0]
            ids = semantic.get("ids", [[]])[0]

            for chroma_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
                filename = str(metadata.get("filename", "unknown"))
                page = int(metadata.get("page", 0) or 0)
                section = str(metadata.get("section", "General"))
                key = f"chunk:{chroma_id}"
                hits[key] = SearchHit(
                    filename=filename,
                    page=page,
                    section=section,
                    text=document,
                    score=round(1 - distance, 4),
                    source_type="semantic",
                    citation=format_citation(filename, page, section),
                )

        for chunk in self._db.search_chunks_fts(query, limit=n_results):
            key = f"chunk:{chunk.chroma_id}"
            rank_score = 0.75
            existing = hits.get(key)
            if existing:
                existing.score = round(max(existing.score, rank_score), 4)
                existing.source_type = "hybrid"
            else:
                hits[key] = SearchHit(
                    filename=chunk.filename,
                    page=chunk.page,
                    section=chunk.section,
                    text=chunk.content,
                    score=rank_score,
                    source_type="keyword",
                    citation=format_citation(chunk.filename, chunk.page, chunk.section),
                )

        amount_match = re.search(r"\d[\d,]*\.\d{2}", query)
        if amount_match:
            amount_query = amount_match.group(0)
            for txn in self._db.list_transactions(search=amount_query, limit=n_results)[0]:
                key = f"txn:{txn.id}"
                hits[key] = SearchHit(
                    filename=txn.filename,
                    page=txn.page,
                    section=txn.section or "Transactions",
                    text=format_transaction_line(txn),
                    score=0.9,
                    source_type="exact_amount",
                    citation=format_citation(txn.filename, txn.page, txn.section or "Transactions"),
                )

        for txn in self._db.search_transactions_fts(query, limit=n_results):
            key = f"txn:{txn.id}"
            if key in hits:
                continue
            hits[key] = SearchHit(
                filename=txn.filename,
                page=txn.page,
                section=txn.section or "Transactions",
                text=format_transaction_line(txn),
                score=0.7,
                source_type="keyword",
                citation=format_citation(txn.filename, txn.page, txn.section or "Transactions"),
            )

        ranked = sorted(hits.values(), key=lambda hit: hit.score, reverse=True)
        return ranked[:n_results]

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
        return self._db.list_transactions(
            filename=filename,
            date_from=date_from,
            date_to=date_to,
            search=search,
            offset=offset,
            limit=limit,
        )

    def get_summaries(self, filename: str | None = None) -> list[StatementSummary]:
        return self._db.get_summaries(filename)

    def format_transactions(self, rows: list[TransactionRow], total: int, offset: int) -> str:
        if not rows:
            return "No transactions matched the query."

        lines = [f"Showing {offset + 1}-{offset + len(rows)} of {total} transactions:"]
        for row in rows:
            lines.append(
                f"- {format_citation(row.filename, row.page, row.section or 'Transactions')} "
                f"{row.txn_date} | {row.description} | {row.amount_raw or row.amount}"
            )
        return "\n".join(lines)

    def format_summary(self, summaries: list[StatementSummary]) -> str:
        if not summaries:
            return "No statement summaries are indexed."

        blocks: list[str] = []
        for summary in summaries:
            lines = [
                f"Statement: {summary.filename}",
                f"Pages: {summary.page_count}",
            ]
            if summary.statement_date:
                lines.append(f"Statement date: {summary.statement_date}")
            if summary.payment_due_date:
                lines.append(f"Payment due date: {summary.payment_due_date}")
            if summary.current_balance is not None:
                lines.append(f"Current balance: {summary.current_balance:.2f}")
            if summary.minimum_payment is not None:
                lines.append(f"Minimum payment: {summary.minimum_payment:.2f}")
            if summary.previous_balance is not None:
                lines.append(f"Previous balance: {summary.previous_balance:.2f}")
            if summary.credit_limit is not None:
                lines.append(f"Credit limit: {summary.credit_limit:.2f}")
            if summary.rewards_points:
                lines.append(f"Rewards: {summary.rewards_points}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def format_search_results(self, hits: list[SearchHit]) -> str:
        if not hits:
            return "No relevant document excerpts were found."

        sections: list[str] = []
        for index, hit in enumerate(hits, start=1):
            sections.append(
                f"[{index}] {hit.citation} (score: {hit.score}, type: {hit.source_type})\n{hit.text}"
            )
        return "\n\n".join(sections)


def format_citation(filename: str, page: int, section: str) -> str:
    page_label = f"p.{page}" if page else "p.?"
    section_label = section.strip() or "General"
    return f"{filename} {page_label} | {section_label}"


def format_transaction_line(txn: TransactionRow) -> str:
    amount = txn.amount_raw or (f"{txn.amount:.2f}" if txn.amount is not None else "")
    date = txn.txn_date or "N/A"
    return f"{date} | {txn.description} | {amount} {txn.currency}"


def create_tools(store: DocumentStore):
    from agent_framework import tool

    @tool
    def search_documents(
        query: Annotated[str, "Question or keywords to search across statement text and transactions."],
        n_results: Annotated[int, "Number of results to return (1-20)."] = 8,
    ) -> str:
        """Hybrid search over indexed documents using semantic and keyword matching."""
        limit = max(1, min(n_results, 20))
        return store.format_search_results(store.hybrid_search(query, n_results=limit))

    @tool
    def list_transactions(
        filename: Annotated[str | None, "Optional exact filename filter."] = None,
        date_from: Annotated[str | None, "Optional start date filter, e.g. 01 JUN."] = None,
        date_to: Annotated[str | None, "Optional end date filter, e.g. 30 JUN."] = None,
        search: Annotated[str | None, "Optional keyword or amount filter."] = None,
        offset: Annotated[int, "Pagination offset."] = 0,
        limit: Annotated[int, "Number of transactions to return (1-100)."] = 50,
    ) -> str:
        """List transactions with pagination. Use this for full transaction history requests."""
        page_size = max(1, min(limit, 100))
        rows, total = store.list_transactions(
            filename=filename,
            date_from=date_from,
            date_to=date_to,
            search=search,
            offset=max(0, offset),
            limit=page_size,
        )
        return store.format_transactions(rows, total, max(0, offset))

    @tool
    def query_transactions(
        search: Annotated[str, "Keyword, merchant name, or exact amount to match in transactions."],
        filename: Annotated[str | None, "Optional exact filename filter."] = None,
        limit: Annotated[int, "Maximum number of matching transactions (1-50)."] = 20,
    ) -> str:
        """Exact or keyword transaction lookup for amounts, merchants, or dates."""
        page_size = max(1, min(limit, 50))
        rows, total = store.list_transactions(
            filename=filename,
            search=search,
            offset=0,
            limit=page_size,
        )
        return store.format_transactions(rows, total, 0)

    @tool
    def get_statement_summary(
        filename: Annotated[str | None, "Optional exact filename. If omitted, returns all summaries."] = None,
    ) -> str:
        """Get structured statement summary fields such as balances and due dates."""
        return store.format_summary(store.get_summaries(filename))

    return [search_documents, list_transactions, query_transactions, get_statement_summary]


def create_search_tool(store: DocumentStore):
    return create_tools(store)[0]
