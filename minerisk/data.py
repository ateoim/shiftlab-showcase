"""Download, verify, parse and quality-check the UCI seismic-bumps dataset."""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "seismic-bumps.arff"
URL = "https://archive.ics.uci.edu/static/public/266/seismic+bumps.zip"
SHA256 = "aabe512fab65b36d1dfb462650b75cfd8d99d8cc2723e8ecb4e6f5e1caccd5a7"

CATEGORICAL = ["seismic", "seismoacoustic", "shift", "ghazard"]
BUMP_BANDS = ["nbumps2", "nbumps3", "nbumps4", "nbumps5", "nbumps6", "nbumps7", "nbumps89"]
HIGH_BANDS = BUMP_BANDS[2:]  # 10^4 J and above, the "high-energy" threshold
COLUMNS = ["seismic", "seismoacoustic", "shift", "genergy", "gpuls", "gdenergy", "gdpuls",
           "ghazard", "nbumps", *BUMP_BANDS, "energy", "maxenergy", "class"]


def _verify(content: bytes) -> bytes:
    digest = hashlib.sha256(content).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Checksum mismatch: expected {SHA256}, got {digest}")
    return content


def download(path: Path = RAW) -> Path:
    if path.exists():
        _verify(path.read_bytes())
        return path
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    content = _verify(archive.read("seismic-bumps.arff"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def parse(text: str) -> pd.DataFrame:
    lines = [line.strip() for line in text.splitlines()]
    start = next(i for i, line in enumerate(lines) if line.lower() == "@data") + 1
    rows = [line.split(",") for line in lines[start:] if line and not line.startswith("%")]
    frame = pd.DataFrame(rows, columns=COLUMNS)
    for column in COLUMNS:
        if column not in CATEGORICAL:
            frame[column] = pd.to_numeric(frame[column])
    frame["class"] = frame["class"].astype(int)
    frame.index.name = "shift_no"
    return frame


def load() -> pd.DataFrame:
    return parse(download().read_text(encoding="utf-8", errors="replace"))


def high_energy(frame: pd.DataFrame) -> pd.Series:
    """1 where the shift itself recorded a bump of 10^4 J or more."""
    return (frame[HIGH_BANDS].sum(axis=1) > 0).astype(int)


def quality_checks(frame: pd.DataFrame) -> list[dict]:
    """Blocking checks raise in the pipeline; the others are documented findings."""
    checks = []

    def add(name, bad, blocking, note):
        checks.append({"check": name, "exceptions": int(bad), "blocking": blocking,
                       "status": "pass" if bad == 0 else ("FAIL" if blocking else "noted"),
                       "note": note})

    add("row_count", abs(len(frame) - 2584), True, "2,584 shifts expected")
    add("missing_values", frame.isna().sum().sum(), True, "No missing values")
    add("positive_count", abs(frame["class"].sum() - 170), True, "170 hazardous shifts expected")
    add("category_domain", (~frame["seismic"].isin(list("abcd"))).sum()
        + (~frame["shift"].isin(["W", "N"])).sum(), True, "Codes within the documented domain")
    add("max_energy_within_total", (frame["maxenergy"] > frame["energy"]).sum(), True,
        "Largest bump cannot exceed the shift's total energy")
    # The label is defined on the NEXT shift. If it matches the next row's bump
    # counts everywhere, the rows are in time order (which the source never states).
    mismatch = (frame["class"].iloc[:-1].to_numpy() != high_energy(frame).iloc[1:].to_numpy()).sum()
    add("label_matches_next_row", mismatch, True,
        "Label equals 'next row has a bump of 10^4 J or more', so rows are chronological")
    add("bump_bands_sum_to_total", (frame[BUMP_BANDS].sum(axis=1) != frame["nbumps"]).sum(), False,
        "Energy-band counts should add up to nbumps")
    add("duplicate_rows", frame.duplicated().sum(), False,
        "Kept: removing rows would break the time sequence")
    return checks
