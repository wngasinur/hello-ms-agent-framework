# hello-ms-agent

Financial document chat agent with RAG over bank statements. Indexes PDFs and other documents, extracts structured transactions and balances, and answers questions via an LLM with tool access.

## Setup

```bash
uv sync
cp .env.example .env   # add your Fireworks API key
```

Place statement files in the `documents/` folder (gitignored by default).

## Usage

```bash
# Index documents and start interactive chat
uv run hello-ms-agent

# Re-index all documents from scratch
uv run hello-ms-agent --reindex

# Index only, no chat
uv run hello-ms-agent --ingest-only
```

Alternative entry points:

```bash
uv run python -m hello_ms_agent.main
uv run python scripts/main_docling.py   # inspect Docling markdown output
```

## Configuration

Environment variables (see `.env.example`):

| Variable | Description |
|----------|-------------|
| `FIREWORKS_API_KEY` | Fireworks API key (required) |
| `FIREWORKS_BASE_URL` | API base URL |
| `FIREWORKS_MODEL` | Model identifier |

Optional path overrides (defaults resolve to project root):

| Variable | Default |
|----------|---------|
| `DOCUMENTS_DIR` | `./documents` |
| `CHROMA_DIR` | `./chroma_db` |
| `DB_PATH` | `./financial.db` |

## Development

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
uv run ruff format .
```

## Project layout

```
src/hello_ms_agent/   # application package
scripts/              # ad-hoc utilities
tests/                # pytest suite
documents/            # input files (local only)
```
