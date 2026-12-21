# Reproducing CB-19 on the competition branch

CB-19 combines the GPU-FULL ChartLine detector, the 67-feature CB-2 CatBoost
classifier and adjacent-window smoothing. Both paths produce
`/kaggle/working/submission.csv.zip` at a **smoothed score threshold of 0.35**.

| Starting point | Run in order | Compute |
|---|---|---|
| [A. Inference reproduction](#a-inference-reproduction) with pretrained weights | 13 → 24 | Kaggle GPU → Kaggle CPU |
| [B. Full reproduction](#b-full-reproduction) from competition data | GPU-FULL and 10 → 14 → 15 → 16 → path A | Kaggle, local CPU and Colab |
| Existing complete notebook 13 test cache and CB-2 model | [24 only](#a2-build-and-validate-the-submission) | Kaggle CPU |

The original submission scored **0.7267 private** and **0.7044 public** Curve-PQ.
These are historical references. Retraining can change the selected checkpoint,
candidate set and predictions. See [DESIGN.md](DESIGN.md) for the architecture,
feature groups and metric.

## Shared setup

From the repository root, switch to the competition branch and build the code
archive with Python 3.12. Packaging alone uses the standard library.

```bash
git switch competition
git rev-parse HEAD
python scripts/package.py
```

[The packager](scripts/package.py) writes `outputs/chartline.zip` with
`src/chartline/` and `configs/`. Upload it as a private Kaggle input for
GPU-FULL and notebook 13. Both accept the ZIP or its extracted contents.
Colab expects the ZIP itself. Import the linked notebooks separately.

Obtain the [competition data](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing/data)
through an authorized account. Scans, annotations, trained weights and
generated predictions are external to Git. Keep them private. Attach one copy
of each required input so recursive filename searches are unambiguous. Run
cells in order. The Kaggle notebooks can run with Internet off.

## A. Inference reproduction

Start with GPU-FULL `best.pt` and CB-2 `model.cbm` from the saved training
runs or [path B](#b-full-reproduction). Test inference needs no training
annotations, selection CSVs or precomputed track tables.

### A1. Generate test candidates

Run [13_kaggle_candidates.ipynb](notebooks/13_kaggle_candidates.ipynb)
on a Kaggle GPU. Attach the competition test TIFFs and `sample_submission.csv`,
the shared code bundle and exactly one GPU-FULL `best.pt`.

- Keep `TRAIN=False`, `SHARD, SHARDS=0, 1`, `RUN_ID='gpu-full-best-v1'`
  and `PREVIOUS=None` for a fresh run. The default scan search starts at the
  sample CSV's parent. Set `SCANS` to the TIFF folder or ZIP if necessary.
- Confirm 1,000 unique sample IDs. Run the two-well benchmark, then the
  remaining wells. The notebook detects tracks, runs ChartLine in aligned
  1,600-row windows, reconstructs curves and stores features. Preserve the
  0.10 query cutoff and secondary fallback policy.
- Save the Kaggle notebook output version. Verify that
  `/kaggle/working/test_candidates/` contains one `<id>.json.gz` for each
  sample ID. To resume in another session attach the saved output and set
  `PREVIOUS` to its candidate directory. Reuse only results from the same
  weights, code and settings.

### A2. Build and validate the submission

Run [24_kaggle_cb19.ipynb](notebooks/24_kaggle_cb19.ipynb) on Kaggle CPU
with three inputs. Attach the competition sample CSV, the saved notebook 13
output containing `test_candidates/` and a private dataset containing only
the CB-2 `model.cbm`. Notebook 24 is standalone.

1. Check that the notebook finds all 1,000 wells, the 67-feature model
   including `branch`, and `THRESHOLD = 0.35`.
2. Run through the final cell. It deduplicates proposals, predicts CB-2
   probabilities and smooths confident matches across adjacent windows.
   It keeps scores ≥ 0.35, assembles source-pixel curves and uses JSON
   `null` to avoid connecting separate pieces.
3. Wait for **Validated 1000 wells**. Save both `submission.csv.zip` and
   `cb19_audit.csv` from `/kaggle/working/`. The ZIP must contain only
   `submission.csv` with columns `id,curves` in sample ID order. The audit
   records the threshold and candidate counts per well.

The notebook checks IDs, geometry and submission limits before publishing
the ZIP. The limits are 300 curves and 5 million points per well, coordinate
magnitude at most 1 million and curve length at most 2 million pixels.
For an exact replay, compare the uncompressed CSV and audit with the archived
run. ZIP timestamps can differ even if predictions match.

## B. Full reproduction

Use **training batch 2 only**. Preserve IDs as strings. The detector split
uses zones and the classifier split uses wells. The two sets of 250 training
examples refer to different units.

| Versioned input | Purpose |
|---|---|
| [selected_zones.csv](data/selected_zones.csv) | Original 336 manually reviewed zones, styles and split assignments |
| [zones.csv](data/zones.csv) | Geometry for the same 336 keys, including `within_8px` for sampling |
| [b02_classifier_split.csv](data/b02_classifier_split.csv) | 250 training, 32 validation and 30 holdout wells |

Keep Kaggle's `train_curves_b02.csv` under its original name for GPU-FULL.
Use a copy named `train_curves.csv` locally and in Drive. Keep the matching
`train_images_b02.zip` for local and Colab use. Steps B1 and B2 can run
independently.

### B1. Train ChartLine on Kaggle GPU

Import [GPU-FULL.ipynb](notebooks/GPU-FULL.ipynb) into a fresh private
session. Attach the shared code, `selected_zones.csv`, `zones.csv`,
`train_curves_b02.csv` and extracted batch 2 TIFFs under the annotation
directory. Start without a previous `last.pt` to train from scratch.

Use **Save Version → Save & Run All**. The notebook excludes the five
style 4b zones and assigns all style 15 zones to training. Verify **250
training zones and 81 validation zones** before interpreting results.
Keep the [GPU-FULL profile](configs/gpu_full.yaml) and notebook overrides.
Download `GPU-FULL.zip` and extract `best.pt`. Preserve the history, config
and split with it. Use this same checkpoint for B3 and A1.

### B2. Detect training tracks locally

Use a fresh Python environment in the checkout.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Put the batch 2 annotation copy and TIFF archive in `data/`. In
[10_track_detection.ipynb](notebooks/10_track_detection.ipynb) change
`mode='debug'` to **`mode='full'`**. Leave `scans=None` for
`data/train_images_b02.zip` or pass its absolute path. Run detection on
all 500 batch 2 images. Use `resume=False` if earlier cached results came
from different inputs or code.

Copy `tracks.csv` and `image_features.csv` from
`outputs/track_detection/full/` to Drive. Optional checks include
[08](notebooks/08_zone_analysis.ipynb) to regenerate zone statistics,
[11](notebooks/11_track_evaluation.ipynb) to evaluate track coverage and
[12](notebooks/12_track_inference.ipynb) to inspect reconstruction.

### B3. Generate classifier candidates on Colab GPU

Place these seven files together in Google Drive.

```text
MyDrive/chartline/
├── chartline.zip
├── best.pt
├── train_images_b02.zip
├── train_curves.csv
├── b02_classifier_split.csv
├── tracks.csv
└── image_features.csv
```

Run [14_colab_train_candidates.ipynb](notebooks/14_colab_train_candidates.ipynb).
Run the benchmark and continue through all splits. The notebook samples
training windows and processes all eligible validation and holdout windows.
Check `train_candidates/gpu-full-best-b02-v1/manifest.csv` and the
`train/`, `val/` and `holdout/` subfolders for 250, 32 and 30 well files.
Keep this Drive folder mounted for B4 and B5.

### B4. Assign labels on Colab CPU

Run [15_colab_labels.ipynb](notebooks/15_colab_labels.ipynb) through all
three splits. It deduplicates predictions and matches eligible candidates
to annotations within scoring zones. Verify each folder under
`classifier_labels/gpu-full-best-b02-v1/` contains `rows.csv.gz`,
`audit.csv.gz`, `features.json` and `summary.csv`. The candidate schema has
226 fields before adding `branch`. Regenerate labels if matching or
candidate generation changes.

### B5. Train CB-2 and return to inference

Run [16_catboost.ipynb](notebooks/16_catboost.ipynb) on Colab CPU with
the same Drive folder. Keep `RUN_HOLDOUT = False`. CB-2 adds `branch` and
excludes 128 query and 32 pooled features, leaving **67 inputs**. Save
`MyDrive/chartline/classifier/CB-2/model.cbm` and its feature schema.
The classifier alone produces raw scores. Notebook 24 applies smoothing
and the fixed threshold.

Optional [24a_local_cb19_validation.ipynb](notebooks/24a_local_cb19_validation.ipynb)
compares raw and smoothed scores. Copy the Drive `classifier/CB-2/`,
`classifier_labels/gpu-full-best-b02-v1/val/` and
`train_candidates/gpu-full-best-b02-v1/val/` folders under local `outputs/`
with the same relative paths. Keep the batch 2 annotations and split in
`data/`. Retain 0.35 for reproduction regardless of a new sweep's optimum.

**Finish with [A1](#a1-generate-test-candidates) and [A2](#a2-build-and-validate-the-submission)**
using B1's `best.pt` and B5's `model.cbm`. For a new training run, isolate
previous caches before reusing the default names. Notebook 24 checks the
test run ID, so changing it requires a corresponding change in its input
validation. Record the Git revision, package versions, checkpoint hashes,
model hash and audit with the submission.
