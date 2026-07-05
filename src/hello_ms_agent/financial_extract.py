from __future__ import annotations

import re
from dataclasses import dataclass, field

from docling.document_converter import DocumentConverter
from docling_core.types.doc import DoclingDocument

from hello_ms_agent.financial_db import StatementSummary

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
DATE_PATTERN = re.compile(r"^\d{2}\s+[A-Z]{3}$", re.IGNORECASE)
AMOUNT_PATTERN = re.compile(r"-?\d[\d,]*\.\d{2}")


@dataclass
class ExtractedDocument:
    summary: StatementSummary
    page_count: int
    transactions: list[dict[str, object]] = field(default_factory=list)
    chunks: list[dict[str, object]] = field(default_factory=list)


class FinancialExtractor:
    def __init__(self, converter: DocumentConverter | None = None) -> None:
        self._converter = converter or DocumentConverter()

    def extract(self, file_path: str, source: str, filename: str, fingerprint: str) -> ExtractedDocument:
        result = self._converter.convert(file_path)
        doc = result.document
        page_count = len(doc.pages) if hasattr(doc, "pages") else 0

        summary = StatementSummary(
            filename=filename,
            source=source,
            page_count=page_count,
            statement_date=None,
            payment_due_date=None,
            current_balance=None,
            minimum_payment=None,
            previous_balance=None,
            credit_limit=None,
            rewards_points=None,
        )

        transactions: list[dict[str, object]] = []
        page_sections = _collect_page_sections(doc)

        for item, _level in doc.iterate_items():
            if type(item).__name__ != "TableItem":
                continue

            page = item.prov[0].page_no if item.prov else None
            dataframe = item.export_to_dataframe(doc=doc)
            columns = [str(column) for column in dataframe.columns]

            if _is_card_summary_table(columns):
                _apply_card_summary_table(summary, dataframe)
                continue

            if _is_summary_table(columns):
                _apply_summary_table(summary, dataframe)
                continue

            if _is_rewards_table(columns):
                _apply_rewards_table(summary, dataframe)
                continue

            if _is_transaction_table(columns):
                section = _section_for_page(page_sections, page)
                table_rows = _extract_transaction_rows(
                    dataframe,
                    page=page or 0,
                    section=section,
                )
                transactions.extend(table_rows)

        if summary.previous_balance is None:
            summary.previous_balance = _find_previous_balance(transactions)

        _apply_header_text(summary, doc)
        chunks = build_chunks_from_doc(doc, fingerprint=fingerprint)

        return ExtractedDocument(
            summary=summary,
            page_count=page_count,
            transactions=transactions,
            chunks=chunks,
        )


def _collect_page_sections(doc: DoclingDocument) -> dict[int, str]:
    sections: dict[int, str] = {}
    current_section = "General"

    for item, _level in doc.iterate_items():
        page = item.prov[0].page_no if getattr(item, "prov", None) else None
        if page is None:
            continue

        item_type = type(item).__name__
        if item_type == "SectionHeaderItem" and getattr(item, "text", "").strip():
            header = item.text.strip()
            current_section = "Transactions" if "PAYMENT DUE DATE" in header.upper() else header
        sections[page] = current_section

    return sections


def _section_for_page(page_sections: dict[int, str], page: int | None) -> str:
    if page is None:
        return "General"
    return page_sections.get(page, "General")


def _apply_header_text(summary: StatementSummary, doc: DoclingDocument) -> None:
    for item, _level in doc.iterate_items():
        if type(item).__name__ != "SectionHeaderItem":
            continue
        header = getattr(item, "text", "").strip()
        if not header:
            continue
        if summary.payment_due_date is None:
            match = re.search(r"Payment Due Date:\s*(.+)", header, re.IGNORECASE)
            if match:
                summary.payment_due_date = match.group(1).split("Statement Date:")[0].strip()
        if summary.statement_date is None:
            match = re.search(r"Statement Date:\s*(.+)", header, re.IGNORECASE)
            if match:
                summary.statement_date = match.group(1).split("Payment Due Date:")[0].strip()


def build_chunks_from_doc(doc: DoclingDocument, fingerprint: str) -> list[dict[str, object]]:
    page_buffers: dict[int, dict[str, list[str]]] = {}
    current_section = "General"

    for item, _level in doc.iterate_items():
        page = item.prov[0].page_no if getattr(item, "prov", None) else None
        if page is None:
            continue

        item_type = type(item).__name__
        if item_type == "SectionHeaderItem" and getattr(item, "text", "").strip():
            header = item.text.strip()
            current_section = "Transactions" if "PAYMENT DUE DATE" in header.upper() else header

        text = _item_text(item, doc)
        if not text:
            continue

        page_buffers.setdefault(page, {}).setdefault(current_section, []).append(text)

    chunks: list[dict[str, object]] = []
    chunk_index = 0

    for page in sorted(page_buffers):
        for section, parts in page_buffers[page].items():
            combined = "\n".join(parts)
            for piece in _split_text(combined):
                chunks.append(
                    {
                        "page": page,
                        "section": section,
                        "chunk_index": chunk_index,
                        "content": piece,
                        "chroma_id": f"{fingerprint}:{chunk_index}",
                    }
                )
                chunk_index += 1

    return chunks


def _item_text(item: object, doc: DoclingDocument) -> str:
    item_type = type(item).__name__
    if item_type == "TableItem":
        dataframe = item.export_to_dataframe(doc=doc)
        return dataframe.to_string(index=False)
    if hasattr(item, "text"):
        return str(item.text).strip()
    return ""


def _split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    pieces: list[str] = []
    start = 0
    while start < len(normalized):
        end = start + chunk_size
        piece = normalized[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return pieces


def _is_card_summary_table(columns: list[str]) -> bool:
    joined = " ".join(columns).upper()
    return "YOUR CITIBANK CARDS" in joined or (
        "CURRENT BALANCE" in joined and "MINIMUM PAYMENT" in joined and "DESCRIPTION" not in joined
    )


def _is_rewards_table(columns: list[str]) -> bool:
    joined = " ".join(columns).upper()
    return "REWARD" in joined and "POINT" in joined


def _apply_card_summary_table(summary: StatementSummary, dataframe) -> None:
    for _, row in dataframe.iterrows():
        values = [str(value).strip() for value in row.tolist()]
        for value in values:
            amount = _parse_amount(value)
            if amount is None:
                continue
        if len(values) >= 4:
            summary.current_balance = summary.current_balance or _parse_amount(values[1])
            summary.minimum_payment = summary.minimum_payment or _parse_amount(values[3])


def _apply_rewards_table(summary: StatementSummary, dataframe) -> None:
    for _, row in dataframe.iterrows():
        label = str(row.iloc[0]).strip()
        value = str(row.iloc[1]).strip() if len(row) > 1 else ""
        if "MILE" in label.upper() or "POINT" in label.upper():
            summary.rewards_points = value


def _is_summary_table(columns: list[str]) -> bool:
    joined = " ".join(columns).upper()
    return "YOUR BILL SUMMARY" in joined or (
        "CURRENT BALANCE" in joined and "STATEMENT DATE" in joined
    )


def _is_transaction_table(columns: list[str]) -> bool:
    joined = " ".join(columns).upper()
    return "DESCRIPTION" in joined and ("AMOUNT" in joined or "DATE" in joined)


def _apply_summary_table(summary: StatementSummary, dataframe) -> None:
    columns = [str(column) for column in dataframe.columns]
    if "YOUR BILL SUMMARY" in " ".join(columns).upper():
        header_value = str(columns[1]) if len(columns) > 1 else ""
        if header_value and not header_value.startswith("$"):
            summary.statement_date = header_value

    for _, row in dataframe.iterrows():
        label = str(row.iloc[0]).strip()
        value = str(row.iloc[1]).strip() if len(row) > 1 else ""
        upper = label.upper()

        if "STATEMENT DATE" in upper and "CREDIT LIMIT" in upper:
            if summary.credit_limit is None:
                summary.credit_limit = _parse_amount(value)
            continue
        if "STATEMENT DATE" in upper and summary.statement_date is None:
            summary.statement_date = value
        elif "PAYMENT DUE DATE" in upper:
            summary.payment_due_date = value
        elif "CURRENT BALANCE" in upper and summary.current_balance is None:
            summary.current_balance = _parse_amount(value)
        elif "MINIMUM PAYMENT" in upper and summary.minimum_payment is None:
            summary.minimum_payment = _parse_amount(value)
        elif "CREDIT LIMIT" in upper:
            summary.credit_limit = _parse_amount(value)
        elif "PREVIOUS STATEMENT" in upper or "PREVIOUS BALANCE" in upper:
            summary.previous_balance = _parse_amount(value)

    if "REWARD" in " ".join(str(column) for column in dataframe.columns).upper():
        for _, row in dataframe.iterrows():
            label = str(row.iloc[0]).strip()
            value = str(row.iloc[1]).strip() if len(row) > 1 else ""
            if "MILE" in label.upper() or "POINT" in label.upper():
                summary.rewards_points = value


def _extract_transaction_rows(
    dataframe,
    *,
    page: int,
    section: str,
) -> list[dict[str, object]]:
    columns = [str(column) for column in dataframe.columns]
    date_col = _find_column(columns, ("DATE",))
    description_col = _find_column(columns, ("DESCRIPTION",))
    amount_col = _find_column(columns, ("AMOUNT",))

    if description_col is None:
        return []

    rows: list[dict[str, object]] = []
    for row_index, row in dataframe.iterrows():
        description = str(row[description_col]).strip()
        upper = description.upper()
        if not description or upper.startswith("TRANSACTIONS FOR"):
            continue
        if upper.startswith("SUB-TOTAL"):
            continue
        if "WORLDMASTER" in upper and "WIYANTO" in upper:
            continue

        txn_date = str(row[date_col]).strip() if date_col is not None else ""
        amount_raw = str(row[amount_col]).strip() if amount_col is not None else ""
        amount = _parse_amount(amount_raw)

        if not txn_date and not amount_raw and "BALANCE" not in description.upper():
            continue

        rows.append(
            {
                "page": page,
                "section": section,
                "txn_date": txn_date,
                "description": description,
                "amount": amount,
                "amount_raw": amount_raw,
                "currency": "SGD",
                "row_index": int(row_index),
            }
        )

    return rows


def _find_column(columns: list[str], keywords: tuple[str, ...]) -> str | None:
    for column in columns:
        upper = column.upper()
        if any(keyword in upper for keyword in keywords):
            return column
    return None


def _parse_amount(value: str) -> float | None:
    if not value:
        return None
    cleaned = value.replace("$", "").replace(",", "").strip()
    negative = cleaned.startswith("(") and cleaned.endswith(")")
    if negative:
        cleaned = cleaned[1:-1]
    match = AMOUNT_PATTERN.search(cleaned)
    if not match:
        return None
    try:
        amount = float(match.group(0).replace(",", ""))
        return -amount if negative else amount
    except ValueError:
        return None


def _find_previous_balance(transactions: list[dict[str, object]]) -> float | None:
    for row in transactions:
        description = str(row.get("description", "")).upper()
        if "BALANCE PREVIOUS STATEMENT" in description or "PREVIOUS STATEMENT" in description:
            amount = row.get("amount")
            if isinstance(amount, (int, float)):
                return float(amount)
    return None
