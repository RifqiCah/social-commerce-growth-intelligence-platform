"""Helpers to load local datasets from the data folder.

Keep raw datasets out of Git. Put downloaded files in data/raw/ and use this
module to inspect or load them locally.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterable

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"


def list_files(folder: Path) -> list[Path]:
    """Return all files in a folder, sorted by name."""
    if not folder.exists():
        return []
    return sorted([path for path in folder.iterdir() if path.is_file()])


def load_csv(file_name: str, folder: Path = RAW_DIR) -> pd.DataFrame:
    """Load a CSV file from the selected folder."""
    file_path = folder / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return pd.read_csv(file_path)


def load_parquet(file_name: str, folder: Path = RAW_DIR) -> pd.DataFrame:
    """Load a Parquet file from the selected folder."""
    file_path = folder / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return pd.read_parquet(file_path)


def load_item_properties(folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load and combine the RetailRocket item properties parts."""
    part1 = folder / "item_properties_part1.csv"
    part2 = folder / "item_properties_part2.csv"
    if not part1.exists():
        raise FileNotFoundError(f"File not found: {part1}")
    if not part2.exists():
        raise FileNotFoundError(f"File not found: {part2}")

    frames = [pd.read_csv(part1), pd.read_csv(part2)]
    return pd.concat(frames, ignore_index=True)


def load_category_tree(folder: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load the RetailRocket category tree file."""
    file_path = folder / "category_tree.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return pd.read_csv(file_path)


def describe_folder(folder: Path) -> pd.DataFrame:
    """Create a small file inventory for a folder."""
    records: Iterable[dict[str, object]] = (
        {
            "file_name": path.name,
            "extension": path.suffix.lower(),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        }
        for path in list_files(folder)
    )
    return pd.DataFrame(records)


def list_zip_contents(zip_file_name: str, folder: Path = RAW_DIR) -> pd.DataFrame:
    """Return a small inventory of files inside a zip archive."""
    zip_path = folder / zip_file_name
    if not zip_path.exists():
        raise FileNotFoundError(f"File not found: {zip_path}")

    with zipfile.ZipFile(zip_path) as archive:
        records = (
            {
                "file_name": info.filename,
                "size_mb": round(info.file_size / (1024 * 1024), 2),
                "compressed_mb": round(info.compress_size / (1024 * 1024), 2),
            }
            for info in archive.infolist()
            if not info.is_dir()
        )
        return pd.DataFrame(records)


def extract_zip(zip_file_name: str, target_folder: Path = PROCESSED_DIR, folder: Path = RAW_DIR) -> Path:
    """Extract a zip archive into a target folder and return that folder path."""
    zip_path = folder / zip_file_name
    if not zip_path.exists():
        raise FileNotFoundError(f"File not found: {zip_path}")

    target_folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(target_folder)
    return target_folder


if __name__ == "__main__":
    print("Raw files:")
    print(describe_folder(RAW_DIR).to_string(index=False))