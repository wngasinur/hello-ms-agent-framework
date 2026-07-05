from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = project_root()
DOCUMENTS_DIR = Path(os.environ.get("DOCUMENTS_DIR", PROJECT_ROOT / "documents"))
CHROMA_DIR = Path(os.environ.get("CHROMA_DIR", PROJECT_ROOT / "chroma_db"))
DB_PATH = Path(os.environ.get("DB_PATH", PROJECT_ROOT / "financial.db"))
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".html", ".htm", ".md", ".txt", ".xlsx"}
