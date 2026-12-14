
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "interim"
OUTPUT_FILE = OUTPUT_DIR / "paderborn_pdf_text.csv"
ERROR_FILE = OUTPUT_DIR / "paderborn_pdf_extraction_errors.csv"


def identify_document_type(filename: str) -> str:
    if filename.startswith("measuring_log_"):
        return "measuring_log"

    return "bearing_documentation"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(DATA_ROOT.rglob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found under {DATA_ROOT}")

    extracted_records = []
    errors = []

    print(f"Found {len(pdf_files)} PDF files.")

    for pdf_path in pdf_files:
        bearing_id = pdf_path.parent.name

        try:
            reader = PdfReader(str(pdf_path))

            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""

                extracted_records.append(
                    {
                        "bearing_id": bearing_id,
                        "document_type": identify_document_type(
                            pdf_path.name
                        ),
                        "filename": pdf_path.name,
                        "relative_path": str(
                            pdf_path.relative_to(PROJECT_ROOT)
                        ),
                        "page_number": page_number,
                        "text": text,
                        "character_count": len(text),
                    }
                )

            print(
                f"Processed {pdf_path.name}: "
                f"{len(reader.pages)} pages"
            )

        except Exception as exc:
            errors.append(
                {
                    "bearing_id": bearing_id,
                    "filename": pdf_path.name,
                    "relative_path": str(
                        pdf_path.relative_to(PROJECT_ROOT)
                    ),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )

            print(f"ERROR: {pdf_path.name}: {exc}")

    pd.DataFrame(extracted_records).to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        errors,
        columns=[
            "bearing_id",
            "filename",
            "relative_path",
            "error_type",
            "error_message",
        ],
    ).to_csv(
        ERROR_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nPDF extraction summary")
    print("----------------------")
    print(f"PDF files discovered: {len(pdf_files)}")
    print(f"Pages extracted: {len(extracted_records)}")
    print(f"PDF extraction errors: {len(errors)}")
    print(f"Extracted text: {OUTPUT_FILE}")
    print(f"Error log: {ERROR_FILE}")


if __name__ == "__main__":
    main()
