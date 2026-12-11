
from pathlib import Path

from scipy.io import loadmat, whosmat


DATA_ROOT = Path("data/raw/paderborn/extracted")
TARGET_FILENAME = "N15_M01_F10_KA08_2.mat"


def main():
    matches = list(DATA_ROOT.rglob(TARGET_FILENAME))

    if len(matches) != 1:
        print(f"Expected one matching file; found {len(matches)}")
        for path in matches:
            print(path)
        return

    path = matches[0]

    print("=" * 75)
    print("FAILED MATLAB FILE INVESTIGATION")
    print("=" * 75)

    print(f"Path: {path}")
    print(f"File size: {path.stat().st_size:,} bytes")

    with path.open("rb") as file:
        header = file.read(256)

    print("\nFILE HEADER")
    print("-" * 50)
    print(repr(header[:128]))

    print("\nMATLAB VARIABLE INSPECTION")
    print("-" * 50)

    try:
        variables = whosmat(path)
        print("whosmat succeeded:")
        for variable in variables:
            print(variable)
    except Exception as exc:
        print(f"whosmat failed: {type(exc).__name__}: {exc}")

    print("\nDEFAULT LOADMAT")
    print("-" * 50)

    try:
        data = loadmat(path)
        print("loadmat succeeded.")
        print("Variables:", [k for k in data if not k.startswith("__")])
    except Exception as exc:
        print(f"loadmat failed: {type(exc).__name__}: {exc}")

    print("\nLOADMAT WITHOUT COMPRESSED-DATA INTEGRITY CHECK")
    print("-" * 50)

    try:
        data = loadmat(
            path,
            verify_compressed_data_integrity=False,
        )
        print("Alternative loadmat succeeded.")
        print("Variables:", [k for k in data if not k.startswith("__")])
    except Exception as exc:
        print(f"Alternative loadmat failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
