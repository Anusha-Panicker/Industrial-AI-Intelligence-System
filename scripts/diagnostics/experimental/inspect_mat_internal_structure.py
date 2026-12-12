
import traceback
from pathlib import Path

from scipy.io import loadmat, whosmat
from scipy.io.matlab import matfile_version

FILE = Path(
    "data/raw/paderborn/extracted/KA08/KA08/"
    "N15_M01_F10_KA08_2.mat"
)


def main():
    print(f"File: {FILE}")
    print(f"Size: {FILE.stat().st_size:,} bytes")

    print("\n1. MATLAB version")
    print(matfile_version(FILE))

    print("\n2. Variable directory")
    print(whosmat(FILE))

    print("\n3. Attempt loading only the top-level variable")
    try:
        result = loadmat(
            FILE,
            variable_names=["N15_M01_F10_KA08_2"],
            struct_as_record=True,
            squeeze_me=False,
        )
        print("SUCCESS")
        print(result.keys())
    except Exception:
        traceback.print_exc()

    print("\n4. Compare with a neighbouring recording")
    reference = FILE.with_name("N15_M01_F10_KA08_1.mat")

    try:
        result = loadmat(reference)
        print("Reference recording loaded successfully.")
        print(result.keys())
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    main()
