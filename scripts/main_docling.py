"""Ad-hoc script to inspect Docling markdown output for a sample PDF."""

from docling.document_converter import DocumentConverter

from hello_ms_agent.config import DOCUMENTS_DIR, PROJECT_ROOT


def main() -> None:
    sample_pdf = DOCUMENTS_DIR / "eStatement_Jul2026.pdf"
    if not sample_pdf.exists():
        sample_pdf = PROJECT_ROOT / "documents" / "eStatement_Jul2026.pdf"

    converter = DocumentConverter()
    result = converter.convert(str(sample_pdf))
    print(result.document.export_to_markdown())


if __name__ == "__main__":
    main()
