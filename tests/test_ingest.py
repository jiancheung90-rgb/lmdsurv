"""Only generated Part 10 fixtures are used in these offline tests."""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRLittleEndian,
    PositronEmissionTomographyImageStorage,
)

from lmdsurv.config import Paths, patient_id_from_case
from lmdsurv.data import dicom_audit
from lmdsurv.ingest import IngestError, ingest, main

SYNTHETIC = patient_id_from_case(999)


def write_instance(path: Path, modality="PT", study="1.2", series="1.2.1", sop="1.2.1.1",
                   patient=SYNTHETIC, value=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = CTImageStorage if modality == "CT" else PositronEmissionTomographyImageStorage
    meta.MediaStorageSOPInstanceUID = sop
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientID = patient
    ds.PatientName = "Synthetic^Example"
    ds.StudyInstanceUID = study
    ds.SeriesInstanceUID = series
    ds.SOPInstanceUID = sop
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.Modality = modality
    ds.Rows = ds.Columns = ds.SamplesPerPixel = 1
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = value.to_bytes(2, "little")
    ds.save_as(path)
    return path


def test_local_copy(tmp_path, monkeypatch, capsys):
    source = tmp_path / "local"
    paths = Paths(workspace=tmp_path / "work")
    paths.dicom.parent.mkdir(parents=True)
    first = write_instance(source / "nested" / "a.dcm")
    write_instance(source / "more" / "nested" / "b", sop="1.2.1.2")
    write_instance(source / "ct.dcm", modality="CT", series="1.2.2", sop="1.2.2.1")
    write_instance(source / "other.dcm", modality="SR", series="1.2.3", sop="1.2.3.1")
    shutil.copyfile(first, source / "duplicate.dcm")
    (source / "license.txt").write_text("Not a DICOM file", encoding="utf-8")
    snapshot = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    monkeypatch.setattr(sys, "argv", ["ingest", "--source", str(source), "--workspace", str(paths.workspace)])
    main()
    output = capsys.readouterr()
    assert not output.err
    assert json.loads(output.out) == {"series": 2, "images": 3, "duplicates": 1, "skipped": 2}
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == snapshot
    index = paths.series_index.read_text(encoding="utf-8")
    assert "Synthetic" not in index and "nested" not in index
    assert [s["ImageCount"] for s in json.loads(index)] == [2, 1]
    assert dicom_audit.download_finished(paths.download_state)
    series = dicom_audit.discover_complete_series(paths.dicom)
    assert set(series) == {"1.2.1", "1.2.2"}
    for row in dicom_audit.load_series_index(paths.series_index).itertuples():
        assert len(dicom_audit.list_dicom_files(series[row.series_uid])) == row.index_image_count
    out = paths.dicom / SYNTHETIC / "1.2" / "1.2.1"
    assert json.loads((out / ".complete").read_text()) == {"ImageCount": 2, "Modality": "PT"}
    copied = out / "0000001.dcm"
    assert copied.read_bytes() == first.read_bytes() and not copied.samefile(first)
    with pytest.raises(IngestError, match="nonempty"):
        ingest(source, paths)
    assert paths.series_index.read_text(encoding="utf-8") == index


def test_hardlink_opt_in(tmp_path):
    source = tmp_path / "local"
    original = write_instance(source / "a.dcm")
    paths = Paths(workspace=tmp_path / "work")
    ingest(source, paths, hardlink=True)
    assert next(paths.dicom.rglob("*.dcm")).samefile(original)


@pytest.mark.parametrize("bad_record", [
    {"patient": "../escape"},
    {"series": ""},
    {"patient": patient_id_from_case(998), "sop": "1.2.1.2"},
    {"study": "1.3", "sop": "1.2.1.2"},
    {"modality": "CT", "sop": "1.2.1.2"},
    {"value": 88},
])
def test_inconsistent_records_never_publish_partial_import(tmp_path, bad_record):
    source = tmp_path / "local"
    paths = Paths(workspace=tmp_path / "work")
    write_instance(source / "first.dcm")
    write_instance(source / "second.dcm", **bad_record)
    with pytest.raises(IngestError):
        ingest(source, paths)
    assert not paths.dicom.parent.exists()
    assert not list(paths.data.glob(".ingest-*"))


def test_no_output_in_source(tmp_path):
    write_instance(tmp_path / "instance.dcm")
    paths = Paths(workspace=tmp_path / "work")
    with pytest.raises(IngestError, match="separate"):
        ingest(tmp_path, paths)
    assert not paths.workspace.exists()


def test_corrupt_file_and_empty_source(tmp_path, monkeypatch, capsys):
    paths = Paths(workspace=tmp_path / "work")
    source = tmp_path / "local"
    source.mkdir()
    with pytest.raises(IngestError, match="No PET or CT"):
        ingest(source, paths)
    (source / "private-name.dcm").write_bytes(b"invalid")
    monkeypatch.setattr(sys, "argv", ["ingest", "--source", str(source), "--workspace", str(paths.workspace)])
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    error = capsys.readouterr().err
    assert "private-name" not in error and "Part 10" in error
    assert not paths.download_state.exists()


@pytest.mark.parametrize("at_destination", [False, True])
def test_link_escape(tmp_path, at_destination):
    source = tmp_path / "local"
    write_instance(source / "first.dcm")
    paths = Paths(workspace=tmp_path / "work")
    paths.workspace.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    try:
        os.symlink(other, paths.data if at_destination else source / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks are unavailable.")
    with pytest.raises(IngestError):
        ingest(source, paths)
    assert not list(other.iterdir())
