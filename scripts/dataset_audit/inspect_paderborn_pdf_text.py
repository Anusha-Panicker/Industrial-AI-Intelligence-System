
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "paderborn_pdf_text.csv"
)

data = pd.read_csv(INPUT_FILE)

print("=" * 70)
print("PADERBORN PDF TEXT INSPECTION")
print("=" * 70)

print(f"\nTotal extracted pages: {len(data)}")
print("\nDocuments by type:")
print(data["document_type"].value_counts().to_string())

print("\nText extraction statistics:")
print(data["character_count"].describe().to_string())

print("\nPages with empty or very short text:")
short_pages = data[data["character_count"] < 50]

if short_pages.empty:
    print("None")
else:
    print(
        short_pages[
            ["bearing_id", "filename", "page_number", "character_count"]
        ].to_string(index=False)
    )

for document_type in ["bearing_documentation", "measuring_log"]:
    subset = data[data["document_type"] == document_type]

    print(f"\n{'=' * 70}")
    print(f"SAMPLE: {document_type.upper()}")
    print("=" * 70)

    if subset.empty:
        print("No documents found.")
        continue

    sample = subset.iloc[0]

    print(f"Bearing ID: {sample['bearing_id']}")
    print(f"Filename: {sample['filename']}")
    print(f"Page: {sample['page_number']}")
    print("\nExtracted text:\n")
    print(sample["text"])


print("\n" + "=" * 70)
print("KEYWORD OCCURRENCE COUNTS")
print("=" * 70)

keywords = [
    "healthy",
    "artificial",
    "real damage",
    "damage",
    "inner race",
    "outer race",
    "rolling element",
    "crack",
    "wear",
    "indentation",
]

all_text = data["text"].fillna("").str.lower()

for keyword in keywords:
    count = all_text.str.contains(keyword, regex=False).sum()
    print(f"{keyword:20s}: {count} pages")
