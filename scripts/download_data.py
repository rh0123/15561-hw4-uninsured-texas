"""Download the 2024 ACS 1-year PUMS person file for Texas from Census.
"""

import zipfile
from pathlib import Path
from urllib.request import urlopen

YEAR = 2024
BASE = "https://www2.census.gov/programs-surveys/acs"
PERSON_ZIP_URL = f"{BASE}/data/pums/{YEAR}/1-Year/csv_ptx.zip"
DICTIONARY_URL = f"{BASE}/tech_docs/pums/data_dict/PUMS_Data_Dictionary_{YEAR}.csv"

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def fetch(url: str, dest: Path) -> None:
    """Download one URL to a local file.

    Args:
        url (str): Address to download.
        dest (pathlib.Path): File to write; overwritten if present.

    Returns:
        None. Prints the saved path and size.
    """
    with urlopen(url) as response:
        content = response.read()
    dest.write_bytes(content)
    print(f"Saved {dest.relative_to(RAW_DIR.parent.parent)} ({len(content):,} bytes)")


def main() -> None:
    """Download the Texas person file and dictionary into data/raw/.

    Args:
        None.

    Returns:
        None. Also extracts the CSV files from the downloaded zip.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "csv_ptx.zip"
    fetch(PERSON_ZIP_URL, zip_path)
    fetch(DICTIONARY_URL, RAW_DIR / f"PUMS_Data_Dictionary_{YEAR}.csv")
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if name.lower().endswith(".csv"):
                zf.extract(name, RAW_DIR)
                print(f"Extracted data/raw/{name}")


if __name__ == "__main__":
    main()
