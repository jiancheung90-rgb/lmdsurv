# LMD-Surv

**Lung Metabolic Dynamics Survival Network** is a PyTorch model for estimating remaining overall survival from the date of a post-treatment FDG PET/CT scan. It uses paired pretreatment and post-treatment scans, imaging biomarkers and clinical variables from patients with locally advanced non-small-cell lung cancer.

This repository accompanies *Predicting posttreatment residual overall survival in locally advanced non-small-cell lung cancer using longitudinal FDG PET-CT*.

[Quick start](#quick-start) · [Model](#model) · [Preprocessing](#preprocessing) · [Training](#training) · [Ensembling](#ensembling) · [Tests](#tests)

## Quick start

Use Python 3.11 or later in a fresh virtual environment. Run these commands from the directory containing `pyproject.toml`. The smoke test uses synthetic data and runs on a CPU.

```bash
python -m pip install .
python -m lmdsurv smoke
```

The expected output reports **2,353,266 trainable parameters**, seven regions, 12 survival intervals and nine auxiliary targets.

To inspect the outputs in Python, run

```python
import torch
from lmdsurv.models import build_study_model, make_synthetic_batch

model = build_study_model().eval()
batch = make_synthetic_batch(2, aux_dim=model.config.aux_dim, seed=0)
with torch.inference_mode():
    outputs = model(batch)

print(outputs["survival"].shape)  # torch.Size([2, 12])
print(outputs["risk"].shape)      # torch.Size([2])
print(outputs["aux"].shape)       # torch.Size([2, 9])
```

The model starts with random weights. The example checks tensor shapes only. This research release includes source code and synthetic tests. It does not include patient data or trained weights.

## Model

Separate 3D residual encoders process PET and CT crops. A learned gate combines the two modalities at each visit. Attention pools individual lesions and then combines information across anatomical regions.

| Input or output | Study configuration |
| --- | --- |
| Imaging regions | Individual lesions, total tumour burden, ipsilateral lung, contralateral lung, heart, mediastinum and thorax |
| Temporal features | Pretreatment and post-treatment features, change, rate of change, interaction and elapsed time |
| Clinical inputs | 14 variables with missingness indicators |
| Survival outputs | Survival probabilities at 12 interval endpoints and a Cox log-risk score |
| Auxiliary targets | Pretreatment, post-treatment and change values for SUVpeak, metabolic tumour volume and total lesion glycolysis |

The `baseline_aux` setting enables an auxiliary survival head that learns from eligible pretreatment scans during training. It shares the LMD-Surv encoders. Validation, test and independent holdout patients are excluded from this auxiliary training set.

See the [study configuration](lmdsurv/configs/lmdsurv.yaml), [network implementation](lmdsurv/models/lmdsurv.py), [batch format](lmdsurv/models/batch.py) and [training objectives](lmdsurv/models/losses.py).

## Preprocessing

Obtain the [ACRIN 6668 / RTOG 0235 collection](https://www.cancerimagingarchive.net/collection/acrin-nsclc-fdg-pet/) from The Cancer Imaging Archive under its data use terms. The pipeline reads local DICOM files and clinical forms exported to CSV. It expects the study-specific file layout below.

Set `LMDSURV_WORKSPACE` to a private directory outside the repository. Keep the same setting for import, preprocessing and training. The default is `./workspace`.

```bash
# Bash
export LMDSURV_WORKSPACE="$HOME/lmdsurv-work"
```

```powershell
# PowerShell
$env:LMDSURV_WORKSPACE = Join-Path $HOME "lmdsurv-work"
```

### Clinical inputs

Place these files under the workspace before preprocessing.

| Relative path | Contents |
| --- | --- |
| `data/clinical/set1/forms/` | Development cohort forms, one CSV per form |
| `data/clinical/set2/forms/` | Independent honest-broker cohort forms, one CSV per form |
| `data/clinical/data_dictionary.txt` | UTF-8 form sections, variable labels and option codes |
| `data/clinical/ACRIN-6668-NSCLC-FDG-PET-FEB-04-2020-manifes-nbia-digest.xlsx` | TCIA manifest digest with patient IDs, study and series UIDs, and longitudinal temporal offsets |

Both partitions require `A0.csv`. The [clinical reader](lmdsurv/data/clinical.py) uses the `cn` case-number column and checks the original ACRIN variable labels against the dictionary. It reads forms `A0`, `A1`, `I1`, `TA`, `LE`, `IM`, `QZ`, `Q2`, `O1`, `TF`, `T1`, `F1`, `F2` and `DS` with a `.csv` extension. The spelling `manifes` in the digest filename is intentional. See the [synthetic clinical fixtures](tests/test_clinical.py) for example records.

### Imaging and cohort construction

The study used the fast TotalSegmentator `total` task on a GPU. Install a CUDA-compatible PyTorch build and the segmentation extra. Replace the DICOM source path with your local directory.

```bash
python -m pip install ".[segmentation]"
lmdsurv-ingest --source /path/to/extracted/dicom
lmdsurv preprocess --dry-run
lmdsurv preprocess --gpus 0 --workers 2 --threads 2
```

The importer expects de-identified DICOM `PatientID` values with the prefix `ACRIN-NSCLC-FDG-PET-` and a three-digit suffix. It copies PET and CT images into `data/tcia`. Skip the import step if that directory already contains a completed import. You can preview the pipeline with `lmdsurv preprocess --dry-run` before obtaining any data.

The [preprocessing pipeline](lmdsurv/__main__.py) reconciles clinical outcomes, matches scans to visits, converts PET intensities to SUV, segments organs and lesions, creates crops and extracts [longitudinal biomarkers](lmdsurv/features/). It writes the eligible cohort to `data/derived/cohort.parquet` and the event-stratified folds to `data/derived/splits.json`. To resume after a completed segmentation stage, use `lmdsurv preprocess --from-stage crops`.

Keep all workspace outputs private. Images, split files, logs, checkpoints and predictions can contain patient-level information.

## Training

Preview a single run, then train it on GPU 0.

```bash
lmdsurv-train --fold 0 --seed 0 --dry-run
lmdsurv-train --fold 0 --seed 0 --gpu 0
```

The [training code](lmdsurv/train/trainer.py) fits normalisation statistics on the training partition and selects a checkpoint using inner validation. Each run saves `checkpoint.pt`, `val_predictions.parquet`, `predictions.parquet` and run metadata under `$LMDSURV_WORKSPACE/runs/`.

### Full study schedule

The split seed is 2024. For each of three training seeds, the study used 10 outer folds with five inner validation choices and five additional fits for independent evaluation. This gives **165 fits** in total. The following Bash loop starts the full schedule. Add `--dry-run` to preview the run identifiers.

```bash
for seed in 0 1 2
do
    lmdsurv-train --experiment bench --fold all,inner --val-folds 0-4 --seed "$seed" --gpu 0
done
```

Completed runs are skipped. Interrupted runs resume from the last completed epoch. To restore a locally trained model, call `load_trained_model(run_directory)` from `lmdsurv.train.trainer`. It returns the model and its checkpoint, including training-fold statistics. Load only trusted checkpoints.

## Ensembling

Combine predictions for the same held-out patients and time grid. After the full schedule, this example combines the 15 models trained for the independent honest-broker partition.

```python
from lmdsurv.config import Paths
from lmdsurv.ensemble import ensemble_files

paths = Paths()
members = [
    paths.runs / f"bench_lmdsurv_inner{fold}_s{seed}" / "predictions.parquet"
    for seed in range(3)
    for fold in range(5)
]
ensemble_files(members, paths.workspace / "ensembles" / "hb.parquet")
```

The [ensemble code](lmdsurv/ensemble.py) averages survival probabilities at each time point and averages normalised within-model risk ranks. The ensemble `risk` column gives a relative ranking. Use `risk_mean_1y` for estimated one-year mortality. Choose a new output file on a filesystem that supports hard links.

## Tests

Install the test dependencies and run the [synthetic test suite](tests/).

```bash
python -m pip install ".[test]"
python -m pytest -q
```

These tests cover DICOM import, SUV conversion, clinical data curation, segmentation, feature extraction, model outputs, survival metrics, training, checkpoint recovery and ensembling. The tests run without access to the study cohort.

## Dataset citation

Kinahan, P. E., Muzi, M., Bialecki, B., Herman, B. & Coombs, L. (2019). [Data from the ACRIN 6668 Trial NSCLC-FDG-PET, Version 2](https://doi.org/10.7937/TCIA.2019.30ILQFCL). The Cancer Imaging Archive.
