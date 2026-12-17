"""Stage an existing de-identified ACRIN PET/CT collection for the local audit.

This offline tool preserves file contents. It does not de-identify images or
create clinical forms or the TCIA manifest. Keep the workspace private.
"""
from __future__ import annotations

import argparse
import filecmp
import json
import os
import re
import shutil
import stat
import tempfile
import warnings
from collections.abc import Iterator
from pathlib import Path

import pydicom
from pydicom.errors import InvalidDicomError
from pydicom.uid import UID

from .config import PATIENT_PREFIX, Paths

_TAGS = ("Modality", "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID")


class IngestError(ValueError):
    """An import could not be completed safely."""


def _is_link(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _source_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.iterdir()):
        if _is_link(path):
            raise IngestError("Source contains a link or junction. Use regular directories and files.")
        if path.is_dir():
            yield from _source_files(path)
        elif path.is_file():
            yield path


def _header(path: Path) -> tuple[str, str, str, str, str] | None:
    # Never echo input paths, DICOM values or parser warnings to the terminal.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=list(_TAGS))
        except InvalidDicomError:
            if path.suffix.lower() in {".dcm", ".dicom", ".ima"}:
                raise IngestError("Invalid DICOM file. Expected a DICOM Part 10 header.") from None
            return None
        modality = str(ds.get("Modality", ""))
        if not modality and str(ds.file_meta.get("MediaStorageSOPClassUID", "")) != "1.2.840.10008.1.3.10":
            raise IngestError("A DICOM file has no Modality tag.")
        if modality not in {"PT", "CT"}:
            return None
        patient, study, series, sop = (str(ds.get(tag, "")) for tag in _TAGS[1:])
        if not re.fullmatch(re.escape(PATIENT_PREFIX) + r"[0-9]{3}", patient):
            raise IngestError("Expected de-identified, three-digit ACRIN collection IDs.")
        if not all(UID(value).is_valid for value in (study, series, sop)):
            raise IngestError("Missing or invalid study, series or SOP instance UID.")
        return modality, patient, study, series, sop


def _write_json(path: Path, data: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def _stage(source: Path, stage: Path, hardlink: bool) -> dict[str, int]:
    index: dict[str, dict] = {}
    owners: dict[str, str] = {}
    instances: dict[str, tuple[str, Path]] = {}
    duplicates = skipped = 0
    for path in _source_files(source):
        header = _header(path)
        if header is None:
            skipped += 1
            continue
        modality, patient, study, series, sop = header
        if owners.setdefault(study, patient) != patient:
            raise IngestError("A study UID maps to multiple participants.")
        row = index.setdefault(series, {
            "PatientID": patient, "StudyInstanceUID": study, "SeriesInstanceUID": series,
            "Modality": modality, "ImageCount": 0, "FileSize": 0,
        })
        if row["StudyInstanceUID"] != study or row["Modality"] != modality:
            raise IngestError("Conflicting study or modality for a series UID.")
        folder = stage / "dicom" / patient / study / series
        if sop in instances:
            previous_series, previous_file = instances[sop]
            if previous_series != series or not filecmp.cmp(path, previous_file, shallow=False):
                raise IngestError("Conflicting files share a SOP instance UID.")
            duplicates += 1
            continue
        # Keep filenames short on Windows. The DICOM header retains the SOP UID.
        out = folder / f"{row['ImageCount'] + 1:07d}.dcm"
        instances[sop] = series, out
        if not row["ImageCount"]:
            folder.mkdir(parents=True)
        if hardlink:
            out.hardlink_to(path)
        else:
            shutil.copyfile(path, out)
        row["ImageCount"] += 1
        row["FileSize"] += out.stat().st_size

    if not index:
        raise IngestError("No PET or CT instances found. Extract the DICOM files before import.")
    rows = [index[k] for k in sorted(index)]
    for row in rows:
        folder = stage / "dicom" / row["PatientID"] / row["StudyInstanceUID"] / row["SeriesInstanceUID"]
        _write_json(folder / ".complete", {k: row[k] for k in ("Modality", "ImageCount")})
    (stage / "meta").mkdir()
    _write_json(stage / "meta" / "series_index.json", rows)
    totals = {"series": len(rows), "images": len(instances), "duplicates": duplicates, "skipped": skipped}
    size = sum(r["FileSize"] for r in rows)
    _write_json(stage / "download_state.json", dict(
        status="complete", done=len(rows), total=len(rows), done_bytes=size, total_bytes=size,
        failed=0, active=0, **totals,
    ))
    return totals


def ingest(source: Path, paths: Paths, *, hardlink: bool = False) -> dict[str, int]:
    """Build a new local TCIA tree. Reject overlapping or nonempty targets."""
    source = source.expanduser().resolve(strict=True)
    workspace = paths.workspace.expanduser().resolve()
    data = workspace / "data"
    target = data / "tcia"
    if not source.is_dir():
        raise IngestError("The source must be a directory.")
    if target.is_relative_to(source) or source.is_relative_to(target):
        raise IngestError("Choose separate source and output directories.")
    for path in (data, target):
        if os.path.lexists(path) and (_is_link(path) or not path.is_dir()):
            raise IngestError("The output directory must be a regular directory.")
    if target.exists() and any(target.iterdir()):
        raise IngestError("data/tcia is nonempty. Reuse the existing import or choose a new workspace.")
    data.mkdir(parents=True, exist_ok=True)
    # A failed import never exposes a partial index or completion marker.
    with tempfile.TemporaryDirectory(dir=data, prefix=".ingest-") as temp:
        stage = Path(temp)
        counts = _stage(source, stage, hardlink)
        if target.exists():
            target.rmdir()  # Only removes an empty directory.
        stage.rename(target)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Root of the extracted local DICOM files.")
    parser.add_argument("--workspace", type=Path, default=Paths().workspace, help="Local workspace root.")
    parser.add_argument("--hardlink", action="store_true", help=(
        "Use hard links on the same filesystem. Changes to either copy affect both. "
        "Treat linked images as read-only."
    ))
    args = parser.parse_args()
    try:
        counts = ingest(args.source, Paths(workspace=args.workspace), hardlink=args.hardlink)
    except IngestError as exc:
        parser.error(str(exc))
    except Exception as exc:  # noqa: BLE001 - never expose file paths or tag values in CLI errors
        parser.error(f"Import failed ({type(exc).__name__}). Check inputs, permissions and free space.")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
