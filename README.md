# Wellbore ChartLine

The reference solution for the ROGII wellbore curve tracing competition scored
**0.7267 private Curve-PQ**. CB-19 uses GPU-FULL candidates and CB-2 with
adjacent-window smoothing at 0.35. See [Reproduction flow](REPRODUCTION_FLOW.md)
for training and inference. [Experiments](EXPERIMENTS.md) records the historical
results. The [research-v1.0 snapshot](https://github.com/shchipts/working_env/tree/research-v1.0)
preserves the other classifiers, ensembles and postprocessing notebooks.

See [Design decisions and experiment plan](DESIGN.md) for the architecture, data rules, training parameters and deferred work.

A [ChartLine](https://doi.org/10.3390/s24217015) adaptation for overlapping well-log
curves. A residual feature pyramid uses bidirectional row and column LSTMs and
channel attention at stride 4 and 8. Twenty transformer queries predict independent
masks, existence scores and embeddings from shared features. Training uses
Hungarian assignment, Dice and BCE with optional focal modulation.

## Windows CPU quick start

In PowerShell from the checkout with Python 3.12 installed, run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

1. Copy the extracted [local inputs](data/README.md) to data/. If needed change
   `annotations` in configs/default.yaml. Select the local Jupyter kernel.
2. Run notebook 02. Check alignment with the optional PNG, crossings, gaps and
   candidate wraps. The default center is halfway down zone 2 of 2b4bdd31.
   Change `fixed_center` in configs/cpu_debug.yaml to pick an informative window.
3. In 03 uncomment the two-update override for a quick check. For the full 500
   updates remove that override, rerun the settings cell and use `resume=True`.
   Always use a new run name for a new experiment, e.g.
   `experiment("cpu_debug", run="five_windows", fixed_center=None)`.
   Use the same settings in the other notebooks. Set finetune to a previous
   best.pt path to reuse weights in a fresh run.
4. Run 04 for diagnostics on best.pt. CPU debug uses the training windows again.
   The instance score is twice the sum of optimally matched binary mask Dice
   divided by the total predicted and true counts. It penalizes extra and missing
   curves. It is not official Curve-PQ.
5. Run 05 to export the chosen zone at full width with 400 rows of overlap.
   Each NPZ contains the source bbox, semantic and individual probabilities,
   existence scores, query embeddings and pooled feature means and standard
   deviations. Allow about 30 MB per 1600 × 450 window before compression.
   Query indices are local to each window. For reconstruction and
   classification follow the reproduction flow linked above.

Runs under outputs/ include config, split, history, validation panels and best.pt
and last.pt at validation intervals and the final update. Resume assumes unchanged
data and restores optimizer, scaler, random state and sampling progress. Learning
rate follows the update count. Changing the budget changes the cosine schedule.

## Data and training notes

- The reader caches one scan. Pillow may decode that entire scan. Only one RGB
  window enters the model at a time. White padding is cropped from the outputs.
- Training masks rasterize straight segments directly at native resolution.
  Null breaks and suspected wraps retain instance identity. The provisional wrap
  rule skips segments spanning at least 70% of zone width within 10 rows with
  both endpoints inside the horizontal bounds. Check rapid excursions visually.
  Set wrap_fraction to null to disable it. The scorer's jump handling is unverified.
- For CUDA install the appropriate PyTorch build first and select gpu_50_zones
  or gpu_full. These profiles expect extracted files. Set data_dir to the data
  root and annotations to e.g. train_curves_b*.csv. Scans may be in subfolders.
  GPU-50 and GPU-FULL use manual zone splits. See the GPU-FULL instructions below.
- With fixed_center null, zones up to 8000 rows receive full coverage. Longer
  zones use five anchors, jittered per GPU training epoch and fixed for validation.
  Gradient accumulation uses one window at a time and flushes at epoch end.
  The CPU profile disables jitter. No photometric augmentation is applied.

## Inspect and back up a run

Open [06_training_results.ipynb](notebooks/06_training_results.ipynb) after
the first validation. Select the run folder and run all cells to compare the
best and latest metrics and saved images. Set the optional backup directory
after training finishes to archive both checkpoints, metadata and diagnostics.
Use best.pt for inference and last.pt with resume=True in notebook 03 to continue.

## Compare CPU experiments

1. Edit [configs/cpu_experiments.csv](configs/cpu_experiments.csv). Each ID
   names one output folder. CPU-02 and CPU-03 target image 2b4bdd31, zone 2.
   Fill the remaining IDs and zero-based zone indices before selecting those
   experiments. Their scans and annotation rows must be available. The CSV
   is independent of selected_zones.csv.
2. In [05](notebooks/05_prediction.ipynb), select experiment IDs. The source
   checkpoint defaults to outputs/cpu_debug/best.pt. Set the annotations
   filename or glob in the notebook if needed. The runner always uses CPU.
   Each experiment saves experiment.yaml, metrics.csv and six-panel PNGs.
   Set save_raw to yes for per-window NPZ files. Completed folders are
   skipped. Use a fresh ID to repeat a case or compare another checkpoint.
3. In [06](notebooks/06_training_results.ipynb), list training folder names
   such as cpu_debug and GPU-01. Each gets its own learning_curves.png.
   Inference-only experiments share the source model's training history.
4. In [07](notebooks/07_experiment_results.ipynb), list prediction experiment
   IDs. Choose all, worst_5, a list of zero-based window numbers or an empty
   list for tables only. This refreshes outputs/experiments_summary.csv
   for the selected experiments without running the model.

Anchor mode evaluates fixed positions including the center. Clipped duplicate
starts appear once. Summaries exclude any training overlap, conservatively
using whole training zones for non-fixed training. Full mode includes all
windows, including overlapping ones. Its averages describe the sampled
windows and are not an independent generalization score.

## GPU-01 on Kaggle

Run `python scripts/package.py` from the checkout. Upload the generated
`outputs/chartline.zip` as a private Kaggle dataset. Import
[GPU-01.ipynb](notebooks/GPU-01.ipynb) as a private notebook. Attach the
code dataset, competition training data and a private selected_zones.csv
including 2b4bdd31,2. Enable one GPU and run the notebook. Use only one
copy of each input. No GitHub token or network install is required with
Kaggle's preinstalled dependencies.

This run intentionally uses the CPU debug profile on CUDA, with the same
central window for training and evaluation. After a two-update checkpoint
test, resume to 500. Download GPU-01.zip before ending the session or keep
the completed version outputs. Extract into local outputs/ and select GPU-01
in notebook 06. Keep the matching code archive separately. Kaggle paths
in the saved config refer to input mounts. For Windows inference use local
paths with experiment("cpu_debug", run="GPU-01"). Never enable
single_window_debug for held-out training.

## GPU-50 on Kaggle

Run `python scripts/package.py` and upload
`outputs/chartline.zip` as a private code dataset. Import
`notebooks/GPU-50.ipynb` in a fresh GPU session. Attach the code, ROGII
training data and one external selected_zones_gpu50.csv with image_id, zone_id (zero-based),
visual_style (text), split (37 train and 19 val). This pilot file is separate from the tracked 336-zone selection and is required only to retrain GPU-50. Different zones from the same image
may appear in both splits. Overlapping zones can inflate validation scores.
Start from scratch. Validation runs every 100 optimizer updates through 2,000.
Download GPU-50.zip and extract under outputs/ for notebook 06.
validation_by_style.csv averages validation windows within each style.
For recovery attach the extracted run and set previous in the notebook.

## GPU-FULL on Kaggle

Build with `python scripts/package.py`. Import
`notebooks/GPU-FULL.ipynb` in a fresh private notebook with one GPU.
Attach the following inputs once each. Internet can stay off.

- `outputs/chartline.zip` as a private code dataset
- ROGII training data with extracted batch 2 TIFFs and `train_curves_b02.csv`
- `selected_zones.csv` with image_id, zone_id, visual_style and split
  (336 rows). The notebook excludes 4b and assigns style 15 to training, leaving 250 train and 81 validation zones.
- Original notebook 08 `zones.csv`. Only training keys and within_8px are used.

Use Save Version → Save & Run All. Training starts from scratch. Each epoch
mixes 60% natural windows, 25% proportional to square root of style window
counts and 15% natural windows within dense zones (within_8px ≥ 0.50).
Expected counts cap at 3× natural with excess redistributed proportionally.
Actual cumulative counts appear in sampling_by_style.csv. Validation uses
fixed natural windows every 100 updates and at the final stop. History includes
window means, equal style means and shared/unseen image means when available.
Signed count error is predicted minus true. Best uses window mean instance_score.

The nine-hour session timer includes setup from the first code cell and
scheduled validation. It checks between updates and after validation. Allow
extra time for final validation and export. A platform interruption can lose
unsaved output. For recovery from saved outputs set previous in the notebook
and adjust session_hours for the new session. Keep inputs unchanged.

Download GPU-FULL.zip and extract under outputs. Use GPU-FULL in notebook 06
and point notebook 09 at outputs/GPU-FULL. Keep best.pt for inference,
last.pt for recovery and the full folder for history. Resumable milestone
files checkpoint_002000.pt through checkpoint_008000.pt are kept every
2,000 updates reached. For milestone inference use the filename stem as which.

## Track detection on CPU

Open [10_track_detection](notebooks/10_track_detection.ipynb) and then
[11_track_evaluation](notebooks/11_track_evaluation.ipynb). No model weights
or GPU are needed. Both notebooks share [track_detection.yaml](configs/track_detection.yaml).
Use the same mode, IDs and data paths in both. The initial debug IDs are
`2b4bdd31` and `2b0426c9`. Set `scans=Path(r'D:\logs\train_images_b02.zip')`
or supply a folder containing the extracted scans. The default checks
`data/train_images_b02.zip` first and otherwise searches under `data/`.
Allow temporary disk space for one TIFF. Pillow can decode the full scan.

- Use batch 2 `data/train_curves.csv` with the original id, zone and curves columns.
- Use `data/selected_zones.csv` with image_id, zone_id and visual_style for
  reviewed subsets. Use the original 336 rows to include all surveyed styles.
  To keep GPU-FULL inputs separate, set `selection='reviewed_zones.csv'` in
  both notebooks. No split column, PNGs or zones.csv are required.
- `debug` uses explicit IDs, `selected` runs each reviewed image once and
  `full` uses all image IDs from the annotation file. Each mode processes
  the whole image. The detector itself takes only a PIL scan and settings.
  Original rectangles enter mapping and evaluation after detection.

Notebook 10 caches completed images in `outputs/track_detection/<mode>/cache/`.
Rerun after interruption. Set resume=False when detector code changes.
The final tables are image_features.csv, tracks.csv and track_zone_mapping.csv.
Track IDs are local to an image. Rectangles have exclusive right and bottom
edges. To inspect the layout transition on 2b4bdd31 use y_start=97600 and
height=3200. Set save=True for a PNG under visualizations/<image_id>/.

Notebook 11 writes summary, by_image, by_style, by_curve and failures CSVs
under evaluation/. Review the lowest containment examples first. Compare
primary crops with combined primary and secondary crops. The all scope uses
all evaluation rectangles on processed images, including unreviewed zones.
Selected uses their reviewed subset. Overlapping rectangles count once per
scope. Geometric checks approximate the competition clipping rules and cannot
measure curve separation or score predictions. See [DESIGN.md](DESIGN.md).
