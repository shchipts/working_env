# ChartLine project status

**Competition complete · Development branch `work` · Baseline commit `d3f46f9`**

The best selected submission scored **0.7267 private Curve-PQ** in the
[ROGII wellbore curve tracing competition](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing).
Both selected submissions finished ahead of the other two on the private split.
No submission work remains. Continue on `work` and leave `main` unchanged.

**First task on return:** recover the batch 2 validation cache, reproduce the
0.853516 selection oracle with notebook 19, then measure how much useful
geometry is lost during candidate generation. This first check needs CPU,
annotations and cached polylines. It requires neither training nor test scans.

## Results to preserve

Scores below come from notebook 26 and the final Kaggle submission report.
Higher is better. The holdout column covers 30 batch 2 wells. Kaggle used
30% of test wells for public scoring and 70% for private scoring.

| Submission | Notebook | Holdout | Public | Private | Selected |
|---|---|---:|---:|---:|---|
| CB-19 · CB-2 with adjacent-window smoothing | 24 | 0.7255 | 0.7044 | **0.7267** | Yes |
| CB-20B + PP-2C · ChartLine Hybrid-AS | 27 | 0.7289 | 0.7013 | **0.7263** | Yes |
| CB-20C · ChartLine Triple-WS | 27 | 0.7297 | 0.6972 | 0.7240 | No |
| CB-13 · CB-1 with adjacent-window smoothing | 20 | 0.7295 | 0.7001 | 0.7237 | No |

The entire private spread was 0.0030. CB-19 is the simplest reference for
future work. Keep Hybrid-AS as a second reference. The holdout ranked these
four in reverse public order. Scores this close do not establish that embeddings
hurt generalization or that one classifier reliably wins. The holdout informed
model selection and is now a historical benchmark.

## Resume checklist

1. From a clean checkout run `git switch work`, `git pull --ff-only origin work`
   and `git status -sb`. Read [DESIGN.md](DESIGN.md) for the architecture,
   feature dictionary and scoring rules, and [README.md](README.md) for setup
   and GPU-FULL packaging. Use the private results above alongside DESIGN's
   earlier public results.
2. Recover the private artifacts below. Git contains code and notebooks.
   Verify the saved Kaggle output versions and Drive copies before assuming
   a cache is available. Keep competition data, weights, credentials and
   predictions outside Git. Save package versions, hashes, run configuration
   and notebook versions with each experiment.
3. For local Windows development use Python 3.12 from the repository root.
   CatBoost is an additional dependency for classifier experiments.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt catboost
   .\.venv\Scripts\python.exe -m jupyterlab
   ```

4. Run [19_oracle_classifier](notebooks/19_oracle_classifier.ipynb) locally.
   Confirm 32 validation wells and inspect `windows.csv` and `by_well.csv`
   under `outputs/classifier/oracle/gpu-full-best-b02-v1/`. If scores differ,
   verify split IDs, run metadata, sample flags, deduplication and metric
   revision before starting new experiments.
5. For a second check, [26_colab_holdout](notebooks/26_colab_holdout.ipynb)
   runs all seven frozen configurations. Compare `classifier/holdout_26/models.csv`,
   `paired.csv` and `holdout_by_well.csv` with the historical results.
   Use validation for new development. Avoid further holdout tuning.

### Artifact map

Local roots are `data/` and `outputs/`. Colab uses `MyDrive/chartline/` for
both. Below, `RUN` means `gpu-full-best-b02-v1`. Read IDs as strings,
including leading zeros, and keep style suffixes such as `10b`.

| Artifact | Location and use |
|---|---|
| Minimum oracle inputs | `data/train_curves.csv` (batch 2 only), `data/b02_classifier_split.csv` and `outputs/train_candidates/RUN/val/<image_id>.json.gz`. Preserve the exact split file. |
| Source scans | `train_images_b02.zip` or extracted TIFFs. The local archive was at `D:\ML\competitions\well_scans\data\train_images_b02.zip`. Set `scans` explicitly if moved. Avoid searching folders containing duplicate copies. |
| Detector training | GPU-FULL version of `selected_zones.csv`, notebook 08 `outputs/zone_analysis/zones.csv`, GPU-FULL `best.pt`, config, split, history and sampling reports. Keep `last.pt` and milestones for recovery. |
| Automatic tracks | Notebook 10 `outputs/track_detection/full/` with `tracks.csv`, `image_features.csv` and `track_zone_mapping.csv`. Copy the first two tables to the Drive root for notebook 14. |
| Batch 2 candidates | Notebook 14 `train_candidates/RUN/{train,val,holdout}/` and `manifest.csv`. One compressed JSON per well. Holdout needs all 30 files. |
| Labels | Notebook 15 `classifier_labels/RUN/{train,val}/` with `rows.csv.gz`, `features.json`, `audit.csv.gz`, `summary.csv`. Needed for fitting. Notebook 26 scores directly from candidates and annotations. |
| CatBoost models | `classifier/{CB-1,CB-2,CB-18,CB-25}/model.cbm`. All four are needed for notebook 26. CB-25 is absent from the submitted ensembles. |
| Test cache | Saved Kaggle notebook 13 output `test_candidates/<id>.json.gz` for all 1,000 sample IDs, run `gpu-full-best-v1`. Preserve a saved version independently of the live session. |

### Rebuild order if artifacts are missing

Notebook numbers refer to [notebooks/](notebooks/). Start at the earliest
missing dependency. The notebook headers describe the required private ZIPs.
For source bundles preserve `src/chartline/` and `configs/` at archive root,
including [metric.py](configs/metric.py) for evaluation. Use the names expected
by each notebook, including `chartline_train.zip`, `chartline_labels.zip`,
`chartline_oracle.zip` and `chartline_holdout.zip`. Use a fresh Colab runtime
when replacing code. Old IPython autoreload can fail on Python 3.13.

| Stage | Completed work and recovery path |
|---|---|
| Detector | 02–09 cover preprocessing, CPU experiments, diagnostics and zone analysis. GPU-01 and GPU-50 were pilots. [GPU-FULL](notebooks/GPU-FULL.ipynb) trained from scratch on Kaggle. Restore its best checkpoint before considering a rerun. |
| Tracks | 10 detects on scans alone. Use `mode='full'` for batch 2 and the same mode in 11 for coverage evaluation. Use `resume=True` only with unchanged inputs and logic. Inspect 12 on a few windows before scaling. |
| Candidate generation | 14 on Colab GPU uses the batch 2 scans, annotations, split, tracks, image features, checkpoint and code. Run its benchmark first. 13_kaggle_candidates handles the separate test set on Kaggle GPU with the competition, unpacked source and one `best.pt`. |
| Selection | 15 assigns labels on CPU. 16 fits CB-1 and CB-2 and sweeps thresholds (CB-6). 17 tests classifier variants and smoothing. 23 fits CB-18, 24a validates CB-19, 25 evaluates ensembles and 28 fits CB-25. |
| Diagnostics | 18 tests track subdivision, 19 the oracle, 21 fragment consolidation, 22 track context, 29 adaptive smoothing and 30 short gap repair. 26 is the frozen comparison. |

**Cache safety.** Give changed inputs, weights, track rules or reconstruction
a new run ID and output directory. Rebuild downstream labels and features
when candidates change. For matching changes disable notebook 15 resume.
A cached polyline cannot recover a rejected query or its original mask.
New mask-level experiments need fresh inference or archived mask exports.

## Technical decisions that affect comparisons

- **Separate detection from annotation choice.** Many visible curves are
  unannotated in the wider dataset. ChartLine learns all curves in manually
  reviewed zones. CatBoost estimates which reconstructed candidates count.
  At test time original evaluation zones and visual-style labels are unavailable.
- **Detector baseline.** The 336 reviewed zones yielded 250 training and 81
  validation zones after exclusions. Exclude 4b boundary artifacts and keep
  all three style 15 zones from `1c689a3d` in training. GPU-FULL used 20
  independent mask queries, Hungarian matching, a semantic head, one window
  per forward pass, accumulation of eight and no image augmentation. Sampling
  mixed natural, square-root style and dense windows 60/25/15. Best update
  5,700 reached 0.6503 instance Dice on 347 windows, a different metric from
  Curve-PQ. See [GPU-FULL settings](configs/gpu_full.yaml).
- **Tracks and paths.** Printed grids support detection even with missing
  borders. Primary and fallback crops can overlap. A chart may span several
  tracks, and tracks can change with depth. Use aligned 1,600-row windows,
  secondary fallback and existence cutoff 0.10. Reconstruct up to three paths
  per query, preserve horizontal excursions and encode gaps with nulls.
  Deduplicate near-identical proposals symmetrically before assigning labels
  and at inference. Avoid aggressive partial-overlap suppression because
  genuine solid and dashed curves can coincide for long intervals.
- **Classifier data.** Batch 2 has 500 source images. The separate classifier
  split covers 312 wells, with sampled training windows and full eligible
  validation and holdout windows. Detector zone counts and classifier well
  counts refer to different units. Check detector image overlap explicitly.

| Split | Wells | Planned windows | Raw candidates from notebook 14 |
|---|---:|---:|---:|
| Train | 250 | 5,236 | 28,084 |
| Validation | 32 | 2,565 | 18,980 |
| Holdout | 30 | 3,096 | 20,979 |

- **Features.** The cache stores 226 features. Add the zero-based path
  `branch` for fitting and inference. CB-2 uses 67 inputs covering image
  context (10), relative track layout (2), confidence (3), geometry (10),
  stroke appearance (14), track-window composition (23), neighbor comparisons
  (4) and branch (1). CB-1 and CB-18 add 128 query and 32 pooled features.
  CB-25 uses the reduced set for regression. See the [feature groups](DESIGN.md#classifier-feature-groups).
- **Labels and metric.** Clip to annotated regions for supervision. Exclude
  unscored windows and clipped-away candidates. Weight rows inversely to
  the square root of eligible candidates per well. CB-1 and CB-2 predict
  binary selection. CB-18 and CB-25 predict assigned F, zero for unmatched
  eligible candidates. Training removes pairs below F = 0.5 before assignment.
  Official scoring applies the cutoff after one-to-one assignment. Evaluate
  with `score_per_well(..., chunk=1600, weighted=False)`, 4 px tolerance and
  the 50-sample minimum. Average eligible windows within wells, then wells.

### Reproducing submissions from cached candidates

Use Kaggle CPU with Internet off, competition `sample_submission.csv` and the
saved test cache. Submission notebooks embed inference logic. Keep them in
sync with [classifier code](src/chartline/classifier/) when changing behavior.

- 20 uses CB-1 alone at 0.40. [24](notebooks/24_kaggle_cb19.ipynb) uses CB-2
  alone. Attach only the intended `model.cbm` for each. Both write
  `submission.csv.zip`, so preserve separately. **Verify the submitted CB-19
  threshold** in the saved run's `cb19_audit.csv`. Notebook 24 defaults to
  0.30 while notebook 26 evaluates 0.35. The leaderboard report does not
  identify the executed threshold.
- [27](notebooks/27_kaggle_ensembles.ipynb) expects copies named `cb1.cbm`,
  `cb2.cbm` and `cb18.cbm`. Average CB-2 and clipped CB-18 equally, apply
  adaptive PP-2C, then threshold at 0.35 for `cb20b_pp2c.csv.zip`. The last
  cell averages all three equally and uses standard smoothing at 0.40 for
  `cb20c.csv.zip`. Standard smoothing blends each score equally with the
  median of a matched chain of at least three windows. PP-2C reduces median
  influence as disagreement increases.
- Preserve one row per sample ID and source-pixel integer coordinates.
  Reuse curve slots only across different windows with null separators.
  Validate 300 curves and 5 million points per well, 2 million px per curve
  and coordinate magnitude at most 1 million. Save the audit beside each ZIP.

## Outstanding issues and next experiments

**The largest unresolved question is where useful curves disappear.** On
32 validation wells, standard CB-20B scored 0.757038 and the ground-truth
selection oracle scored 0.853516. The 0.096478 difference is selection
headroom on fixed deduplicated paths. The oracle cannot repair geometry.
The remaining gap to 1 cannot be attributed to ChartLine alone.

1. **Measure losses at each stage.** Start with validation wells `23982536`,
   `1ae33eab` and `1f886529` for visual review. Use `2b4bdd31` and
   `2b0426c9` as track smoke tests. Compare annotated and detected crops
   at identical depths. Record coverage, containment, query saturation and
   mask recall separately from polyline Curve-PQ. Extend the oracle to
   compare raw and deduplicated paths, then compare frozen CB-19 and Hybrid-AS.
   Save per-well deltas, runtime and proposal counts.
2. **Improve candidate generation first.** Vary query threshold and paths
   per mask independently. Inspect merged queries, missed thin strokes,
   wrapping, fragmented paths, dense low-angle crossings and parallel pairs.
   Test semantic recovery only where masks support it. Measure the trade-off
   between extra recall and classifier false positives.
3. **Isolate track and detector failures.** Revisit TD-2 on merged panels
   without splitting every thick central grid line. Compare grid-only scans,
   lithology strips and changing layouts. Test augmentation and separation
   losses after identifying errors that survive correct crops.
4. **Strengthen evaluation before further tuning.** Reserve a new untouched
   batch, preferably competition-recommended batch 11 if available. Group by
   well across detector and classifier stages. Balance rare styles, density
   and annotation quality. Fit on additional batches only after fixing the
   external evaluation protocol.

Keep RC-1 disabled. It moved validation CB-20B from 0.757038 to 0.757100
and the oracle from 0.853516 to 0.853608. PP-2C was more promising, reaching
0.758122 on validation and improving 10 holdout wells with 20 ties versus
standard CB-20B. Retain the modular baseline and change one stage at a time.
