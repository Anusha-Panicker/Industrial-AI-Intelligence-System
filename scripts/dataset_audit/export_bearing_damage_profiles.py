
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data/interim/paderborn_pdf_text.csv"
OUTPUT_FILE = (
    PROJECT_ROOT / "data/interim/paderborn_bearing_damage_profiles.txt"
)


def main() -> None:
    df = pd.read_csv(INPUT_FILE)

    profiles = df[
        df["document_type"].eq("bearing_documentation")
    ].copy()

    profiles = profiles.sort_values(
        ["bearing_id", "page_number"]
    )

    bearing_ids = sorted(profiles["bearing_id"].unique())

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for bearing_id in bearing_ids:
            bearing_pages = profiles[
                profiles["bearing_id"].eq(bearing_id)
            ]

            file.write(f"\n{'=' * 80}\n")
            file.write(f"BEARING ID: {bearing_id}\n")
            file.write(f"{'=' * 80}\n")

            for _, row in bearing_pages.iterrows():
                file.write(
                    f"\n--- {row['filename']} | "
                    f"Page {row['page_number']} ---\n"
                )
                file.write(str(row["text"]))
                file.write("\n")

    print(f"Bearing profiles exported: {len(profiles)} pages")
    print(f"Unique bearing IDs: {len(bearing_ids)}")
    print(f"Expected bearing IDs: 32")
    print(f"Report saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
