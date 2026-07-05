from hello_ms_agent.financial_db import StatementSummary
from hello_ms_agent.financial_reconcile import reconcile_statement


def _summary(**overrides) -> StatementSummary:
    defaults = {
        "filename": "test.pdf",
        "source": "/tmp/test.pdf",
        "page_count": 1,
        "statement_date": None,
        "payment_due_date": None,
        "current_balance": None,
        "minimum_payment": None,
        "previous_balance": None,
        "credit_limit": None,
        "rewards_points": None,
    }
    defaults.update(overrides)
    return StatementSummary(**defaults)


def test_reconcile_matched():
    summary = _summary(previous_balance=50.0, current_balance=100.0)
    transactions = [
        {"description": "Purchase A", "amount": 30.0},
        {"description": "Purchase B", "amount": 20.0},
    ]

    report = reconcile_statement(summary, transactions)

    assert report.status == "matched"
    assert report.transaction_count == 2
    assert report.transaction_total == 50.0
    assert report.expected_balance == 100.0
    assert report.delta == 0.0


def test_reconcile_mismatch():
    summary = _summary(previous_balance=50.0, current_balance=120.0)
    transactions = [{"description": "Purchase A", "amount": 30.0}]

    report = reconcile_statement(summary, transactions)

    assert report.status == "mismatch"
    assert report.delta == 40.0


def test_reconcile_excludes_previous_balance_rows():
    summary = _summary(previous_balance=50.0, current_balance=80.0)
    transactions = [
        {"description": "BALANCE PREVIOUS STATEMENT", "amount": 50.0},
        {"description": "Purchase A", "amount": 30.0},
    ]

    report = reconcile_statement(summary, transactions)

    assert report.transaction_count == 1
    assert report.transaction_total == 30.0
    assert report.status == "matched"


def test_reconcile_insufficient_data():
    summary = _summary()
    transactions = [{"description": "Purchase A", "amount": 10.0}]

    report = reconcile_statement(summary, transactions)

    assert report.status == "insufficient_data"


def test_reconcile_partial():
    summary = _summary(current_balance=100.0)
    transactions = [{"description": "Purchase A", "amount": 10.0}]

    report = reconcile_statement(summary, transactions)

    assert report.status == "partial"
