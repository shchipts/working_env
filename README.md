# Wellbore ChartLine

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
   Query indices are local to each window. Stitching, polyline extraction,
   competition scoring and GradientBoosting remain separate downstream work.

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
  Use the full selection for both profiles. A seeded holdout of roughly 15% of
  image IDs precedes the training zone limit. Inspect split.csv for category
  coverage. Selection is random within the training partition.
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
