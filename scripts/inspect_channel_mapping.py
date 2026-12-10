
from pathlib import Path

from scipy.io import loadmat


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MAT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
    / "KA04"
    / "KA04"
    / "N15_M07_F04_KA04_1.mat"
)


def extract_text(value) -> str:
    if value.size == 0:
        return ""

    return str(value.squeeze().item())


def main() -> None:
    if not MAT_FILE.exists():
     raise FileNotFoundError(f"MAT file not found: {MAT_FILE}")

    mat = loadmat(MAT_FILE)

    variable_names = [
        key for key in mat if not key.startswith("__")
    ]

    if len(variable_names) != 1:
        raise ValueError(
            f"Expected one MATLAB variable, found {len(variable_names)}"
        )

    record = mat[variable_names[0]][0, 0]

    print("\nTIME AXES")
    print("-" * 85)

    for index, axis in enumerate(record["X"].flat, start=1):
        print(
            f"X{index}: "
            f"Raster={extract_text(axis['Raster'])}, "
            f"Samples={axis['Data'].size}"
        )

    print("\nCHANNEL-TO-TIME-AXIS MAPPING")
    print("-" * 85)

    print(
        f"{'Channel':<25} "
        f"{'XIndex':<12} "
        f"{'Raster':<20} "
        f"{'Samples':<12}"
    )

    for channel in record["Y"].flat:
        name = extract_text(channel["Name"])
        raster = extract_text(channel["Raster"])
        x_index = channel["XIndex"].item()
        samples = channel["Data"].size

        print(
            f"{name:<25} "
            f"{x_index:<12} "
            f"{raster:<20} "
            f"{samples:<12}"
        )


if __name__ == "__main__":
    main()
