"""Visual quality-control montages of organ masks and lesion segmentations.

For every segmented visit a PNG is written to ``<qc>/<PatientID>_<visit>.png``
with three panels:

* coronal maximum-intensity projection (MIP) of PET SUV with projected lesion
  contours (one colour per lesion), organ outlines (lungs, heart,
  mediastinum) and, for post-treatment visits, the treated region propagated
  from the pre-treatment lesions (dashed);
* axial MIP of PET over the craniocaudal extent of the lungs with the same
  overlays;
* the axial slice through the hottest lesion voxel (or the lung centre when no
  lesion was accepted), CT in grey with PET in colour when CT is available.

The title gives the lesion rule, whether the central read guided the visit,
the read values used and the QC flags.  Images use radiological convention
(patient right on the viewer's left).  ``<qc>/segmentation_qc_index.csv`` lists
every montage with the visit summary.

Usage::

    python -m lmdsurv.data.qc_montage --workers 2
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import SimpleITK as sitk

from ..config import Paths, get_paths
from ..status import StatusWriter
from . import worker_context
from .segmentation import (ORGAN_FILES, SEGMENTATION_JSON, TREATED_REGION_FILE, limit_worker_threads,
                           to_processing_grid)

log = logging.getLogger("lmdsurv.data.qc_montage")

ORGAN_COLOURS = {"lung_left": "#1f9bd1", "lung_right": "#1f9bd1", "heart": "#d62728", "mediastinum": "#2ca02c"}
TREATED_COLOUR = "#e6a700"
PET_WINDOW = (0.0, 8.0)
CT_WINDOW = (-1000.0, 600.0)
QC_INDEX = "segmentation_qc_index.csv"


def montage_path(paths: Paths, patient_id: str, visit: str) -> Path:
    return paths.qc / f"{patient_id}_{visit}.png"


def _read(path: Path, pixel: int = sitk.sitkFloat32) -> np.ndarray:
    img = to_processing_grid(sitk.ReadImage(str(path), pixel))
    return sitk.GetArrayFromImage(img)


def _lesion_colours(n: int) -> list[Any]:
    import matplotlib

    cmap = matplotlib.colormaps["tab20"]
    return [cmap(i % 20) for i in range(n)]


def render_visit(nifti_dir: Path, mask_dir: Path, out_png: Path) -> dict[str, Any]:
    """Render the QC montage of one visit and return its summary row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seg = json.loads((mask_dir / SEGMENTATION_JSON).read_text())
    row: dict[str, Any] = {"patient_id": seg.get("patient_id"), "visit": seg.get("visit"),
                           "status": seg.get("status"), "png": str(out_png)}
    if seg.get("status") != "ok":
        row["error"] = seg.get("error")
        return row
    pet_img = to_processing_grid(sitk.ReadImage(str(nifti_dir / "pet_suv.nii.gz"), sitk.sitkFloat32))
    sx, sy, sz = pet_img.GetSpacing()
    suv = sitk.GetArrayFromImage(pet_img)
    lesions = _read(mask_dir / "lesions.nii.gz", sitk.sitkUInt16).astype(np.int32)
    organs = {k: _read(mask_dir / f"{k}.nii.gz", sitk.sitkUInt8) > 0 for k in ORGAN_FILES}
    ct = None
    if (nifti_dir / "ct_on_pet.nii.gz").exists():
        ct = _read(nifti_dir / "ct_on_pet.nii.gz")
    treated = None
    if (mask_dir / TREATED_REGION_FILE).exists():
        treated = _read(mask_dir / TREATED_REGION_FILE, sitk.sitkUInt8) > 0

    lungs = organs["lung_left"] | organs["lung_right"]
    zs = np.where(lungs.any(axis=(1, 2)))[0]
    z0, z1 = (int(zs.min()), int(zs.max())) if zs.size else (0, suv.shape[0] - 1)
    pad = int(round(30.0 / sz))
    zlo, zhi = max(0, z0 - pad), min(suv.shape[0] - 1, z1 + pad)
    n_les = int(lesions.max())
    colours = _lesion_colours(max(n_les, 1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0]})
    # Coronal MIP restricted to the thorax with a margin.
    ax = axes[0]
    cor = suv[zlo:zhi + 1].max(axis=1)
    ax.imshow(cor, cmap="gray_r", vmin=PET_WINDOW[0], vmax=PET_WINDOW[1], origin="lower",
              aspect=sz / sx, interpolation="nearest")
    for name, col in ORGAN_COLOURS.items():
        proj = organs[name][zlo:zhi + 1].any(axis=1)
        if proj.any():
            ax.contour(proj.astype(float), levels=[0.5], colors=[col], linewidths=0.8)
    if treated is not None and treated[zlo:zhi + 1].any():
        ax.contour(treated[zlo:zhi + 1].any(axis=1).astype(float), levels=[0.5], colors=[TREATED_COLOUR],
                   linewidths=1.0, linestyles="dashed")
    for k in range(1, n_les + 1):
        proj = (lesions[zlo:zhi + 1] == k).any(axis=1)
        if proj.any():
            ax.contour(proj.astype(float), levels=[0.5], colors=[colours[k - 1]], linewidths=1.4)
    ax.set_title("coronal PET MIP (thorax)")
    # Axial MIP over the lung extent.
    ax = axes[1]
    axl = suv[z0:z1 + 1].max(axis=0)
    ax.imshow(axl, cmap="gray_r", vmin=PET_WINDOW[0], vmax=PET_WINDOW[1], origin="upper",
              aspect=sy / sx, interpolation="nearest")
    for name, col in ORGAN_COLOURS.items():
        proj = organs[name][z0:z1 + 1].any(axis=0)
        if proj.any():
            ax.contour(proj.astype(float), levels=[0.5], colors=[col], linewidths=0.8)
    if treated is not None and treated[z0:z1 + 1].any():
        ax.contour(treated[z0:z1 + 1].any(axis=0).astype(float), levels=[0.5], colors=[TREATED_COLOUR],
                   linewidths=1.0, linestyles="dashed")
    for k in range(1, n_les + 1):
        proj = (lesions[z0:z1 + 1] == k).any(axis=0)
        if proj.any():
            ax.contour(proj.astype(float), levels=[0.5], colors=[colours[k - 1]], linewidths=1.4)
    ax.set_title("axial PET MIP (lung extent)")
    # Axial slice through the hottest lesion voxel.
    ax = axes[2]
    if n_les:
        idx = np.argwhere(lesions > 0)
        zc = int(idx[int(np.argmax(suv[tuple(idx.T)]))][0])
    else:
        zc = (z0 + z1) // 2
    if ct is not None:
        ax.imshow(ct[zc], cmap="gray", vmin=CT_WINDOW[0], vmax=CT_WINDOW[1], origin="upper",
                  aspect=sy / sx, interpolation="nearest")
        ax.imshow(np.ma.masked_less(suv[zc], 1.0), cmap="hot", vmin=0.0, vmax=PET_WINDOW[1], alpha=0.55,
                  origin="upper", aspect=sy / sx, interpolation="nearest")
    else:
        ax.imshow(suv[zc], cmap="gray_r", vmin=PET_WINDOW[0], vmax=PET_WINDOW[1], origin="upper",
                  aspect=sy / sx, interpolation="nearest")
    for name, col in ORGAN_COLOURS.items():
        if organs[name][zc].any():
            ax.contour(organs[name][zc].astype(float), levels=[0.5], colors=[col], linewidths=0.8)
    if treated is not None and treated[zc].any():
        ax.contour(treated[zc].astype(float), levels=[0.5], colors=[TREATED_COLOUR], linewidths=1.0,
                   linestyles="dashed")
    for k in range(1, n_les + 1):
        sl = lesions[zc] == k
        if sl.any():
            ax.contour(sl.astype(float), levels=[0.5], colors=[colours[k - 1]], linewidths=1.6)
    ax.set_title(f"axial slice {zc}" + (" (PET/CT)" if ct is not None else " (PET only)"))
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    pl = seg.get("patient_level") or {}
    flags = textwrap.shorten(", ".join(seg.get("qc_flags") or []) or "none", width=220, placeholder=" ...")
    fig.suptitle(
        f"{seg.get('patient_id')}  {seg.get('visit')}  [{seg.get('partition')}]   lesions={seg.get('n_lesions')}  "
        f"SUVmax={pl.get('suvmax')}  SUVpeak={pl.get('suvpeak')}  MTV={pl.get('mtv_ml')} ml   "
        f"organs={seg.get('organ_source')}  seed={(seg.get('rule_details') or {}).get('seed_level')}\n"
        f"rule={seg.get('lesion_rule')}  {_read_text(seg.get('central_read'))}\n"
        f"QC flags: {flags}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_name("tmp_" + out_png.name)
    fig.savefig(tmp, dpi=90, format="png")
    plt.close(fig)
    os.replace(tmp, out_png)
    row.update(_summary_row(seg, out_png))
    return row


def _read_text(read: dict[str, Any] | None) -> str:
    """One-line description of the central read used by a visit."""
    if not read:
        return "no central read"
    scale = read.get("suv_scale") or 1.0
    txt = (f"read: SUVmax={read.get('suvmax')} n={read.get('n_lesions')} new={read.get('n_new_lesions')} "
           f"MTV={read.get('mtv_ml')} ml")
    if scale != 1.0:
        txt += f" (form SUV x{scale:g})"
    return txt


def _worker(args: tuple[str, str, str]) -> dict[str, Any]:
    nd, md, png = (Path(a) for a in args)
    try:
        return render_visit(nd, md, png)
    except Exception as exc:  # one failing visit must not stop the batch
        log.exception("montage %s failed", png.name)
        return {"png": str(png), "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def _summary_row(seg: dict[str, Any], png: Path) -> dict[str, Any]:
    pl = seg.get("patient_level") or {}
    read = seg.get("central_read") or {}
    return {"patient_id": seg.get("patient_id"), "visit": seg.get("visit"), "status": seg.get("status"),
            "png": str(png), "partition": seg.get("partition"), "lesion_rule": seg.get("lesion_rule"),
            "read_guided": seg.get("read_guided"), "n_lesions": seg.get("n_lesions"), "suvmax": pl.get("suvmax"),
            "suvpeak": pl.get("suvpeak"), "mtv_ml": pl.get("mtv_ml"), "read_suvmax": read.get("suvmax"),
            "read_n_lesions": read.get("n_lesions"), "read_mtv_ml": read.get("mtv_ml"),
            "organ_source": seg.get("organ_source"), "reference_kind": (seg.get("reference") or {}).get("kind"),
            "qc_flags": ";".join(seg.get("qc_flags") or [])}


def run_montages(paths: Paths, *, workers: int = 2, force: bool = False,
                 patients: Sequence[str] | None = None) -> dict[str, Any]:
    """Render montages that are missing or older than their segmentation, then rewrite the index CSV."""
    paths.qc.mkdir(parents=True, exist_ok=True)
    jobs, rows = [], []
    for sj in sorted(paths.masks.glob(f"*/*/{SEGMENTATION_JSON}")):
        md = sj.parent
        pid, visit = md.parent.name, md.name
        if patients and pid not in patients:
            continue
        nd = paths.nifti / pid / visit
        png = montage_path(paths, pid, visit)
        if not force and png.exists() and png.stat().st_mtime >= sj.stat().st_mtime:
            try:
                rows.append(_summary_row(json.loads(sj.read_text()), png))
            except (OSError, json.JSONDecodeError):
                pass
            continue
        jobs.append((str(nd), str(md), str(png)))
    status = StatusWriter("segment_qc", total=len(jobs), directory=paths.status)
    n_failed = 0
    if jobs:
        limit_worker_threads()
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))),
                                 mp_context=worker_context()) as ex:
            futs = [ex.submit(_worker, j) for j in jobs]
            for fut in as_completed(futs):
                r = fut.result()
                n_failed += int(r.get("status") == "failed")
                rows.append(r)
                status.step(message=Path(r.get("png", "")).name)
    index = pd.DataFrame(rows)
    if not index.empty:
        index = index.sort_values(["patient_id", "visit"], na_position="last")
    index.to_csv(paths.qc / QC_INDEX, index=False)
    status.finish(message=f"{len(jobs)} montages rendered, {len(index)} indexed, {n_failed} failed")
    return {"rendered": len(jobs), "indexed": int(len(index)), "failed": n_failed,
            "index": str(paths.qc / QC_INDEX), "created": time.time()}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render QC montages of organ and lesion masks.")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(json.dumps(run_montages(get_paths(), workers=args.workers, force=args.force, patients=args.patients),
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
