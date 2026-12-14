
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "paderborn_pdf_text.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "paderborn_bearing_damage_evidence.csv"
)

data = pd.read_csv(INPUT_FILE)

bearing_docs = data[
    data["document_type"] == "bearing_documentation"
].copy()

keywords = [
    "damage",
    "artificial",
    "real",
    "inner race",
    "outer race",
    "rolling element",
    "indentation",
    "fault",
    "defect",
    "description",
    "location",
    "type",
]

records = []

for _, row in bearing_docs.iterrows():
    text = str(row["text"])
    lines = text.splitlines()

    for index, line in enumerate(lines):
        normalized = line.lower()

        if any(keyword in normalized for keyword in keywords):
            start = max(0, index - 1)
            end = min(len(lines), index + 2)

            evidence = " | ".join(
                item.strip()
                for item in lines[start:end]
                if item.strip()
            )

            records.append(
                {
                    "bearing_id": row["bearing_id"],
                    "filename": row["filename"],
                    "page_number": row["page_number"],
                    "matched_line": line.strip(),
                    "context": evidence,
                }
            )

result = pd.DataFrame(records)

result.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig",
)

print("Bearing damage evidence inspection")
print("----------------------------------")
print(f"Bearing documentation pages: {len(bearing_docs)}")
print(f"Evidence entries: {len(result)}")
print(f"Unique bearings: {result['bearing_id'].nunique()}")
print(f"Output: {OUTPUT_FILE}")

if not result.empty:
    print("\nEvidence grouped by bearing:\n")

    for bearing_id, group in result.groupby("bearing_id"):
        print(f"\n--- {bearing_id} ---")

        for _, item in group.iterrows():
            print(
                f"Page {item['page_number']}: "
                f"{item['context']}"
            )
