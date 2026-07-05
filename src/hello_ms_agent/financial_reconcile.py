from __future__ import annotations

from dataclasses import dataclass

from hello_ms_agent.financial_db import StatementSummary


@dataclass
class ReconciliationReport:
    filename: str
    transaction_count: int
    previous_balance: float | None
    current_balance: float | None
    transaction_total: float
    expected_balance: float | None
    delta: float | None
    status: str
    notes: list[str]


def reconcile_statement(
    summary: StatementSummary,
    transactions: list[dict[str, object]],
) -> ReconciliationReport:
    notes: list[str] = []
    txn_rows = [
        row
        for row in transactions
        if "BALANCE PREVIOUS STATEMENT" not in str(row.get("description", "")).upper()
        and "PREVIOUS STATEMENT" not in str(row.get("description", "")).upper()
        and "SUB-TOTAL" not in str(row.get("description", "")).upper()
        and row.get("amount") is not None
    ]
    transaction_total = sum(float(row["amount"]) for row in txn_rows)

    previous_balance = summary.previous_balance
    current_balance = summary.current_balance
    expected_balance = None
    delta = None
    status = "unknown"

    if previous_balance is not None and current_balance is not None:
        expected_balance = round(previous_balance + transaction_total, 2)
        delta = round(current_balance - expected_balance, 2)
        if abs(delta) <= 0.05:
            status = "matched"
            notes.append("Transaction sum reconciles with statement balances within $0.05.")
        else:
            status = "mismatch"
            notes.append(
                "Transaction sum does not fully reconcile. "
                "Payments, credits, fees, or parsing gaps may explain the difference."
            )
    elif current_balance is not None:
        status = "partial"
        notes.append("Current balance found but previous balance missing; full reconciliation skipped.")
    else:
        status = "insufficient_data"
        notes.append("Statement balances were not extracted; reconciliation skipped.")

    if not txn_rows:
        notes.append("No parsed transaction rows found.")

    return ReconciliationReport(
        filename=summary.filename,
        transaction_count=len(txn_rows),
        previous_balance=previous_balance,
        current_balance=current_balance,
        transaction_total=round(transaction_total, 2),
        expected_balance=expected_balance,
        delta=delta,
        status=status,
        notes=notes,
    )


def format_reconciliation(report: ReconciliationReport) -> str:
    lines = [
        f"Reconciliation for {report.filename}: {report.status}",
        f"Transactions parsed: {report.transaction_count}",
    ]
    if report.previous_balance is not None:
        lines.append(f"Previous balance: {report.previous_balance:.2f}")
    if report.current_balance is not None:
        lines.append(f"Current balance: {report.current_balance:.2f}")
    lines.append(f"Sum of parsed transaction amounts: {report.transaction_total:.2f}")
    if report.expected_balance is not None:
        lines.append(f"Expected current balance: {report.expected_balance:.2f}")
    if report.delta is not None:
        lines.append(f"Delta: {report.delta:.2f}")
    lines.extend(report.notes)
    return "\n".join(lines)
