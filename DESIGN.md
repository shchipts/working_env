# Wellbore curve recognition design

Current development retains ChartLine and CB-2 with adjacent-window smoothing (CB-19). See [Reproduction flow](REPRODUCTION_FLOW.md) for active runs and [Experiments](EXPERIMENTS.md) for archived comparisons.

This document records the decisions behind the implementation through the Kaggle ensemble submissions. Update it when a decision changes. For an individual experiment,
use its saved `config.yaml`, `split.csv`, history and code revision to reproduce
the run. See the [README](README.md) for installation and notebook commands.

**Training invariant.** one annotated curve keeps one identity across intersections,
gaps, wraps, windows and overlapping zones. Its mask can have disconnected
parts. Two different curves may occupy the same pixel.

## Scope and evidence

The detector learns to trace all curves in manually selected, fully annotated
tracks. A downstream CatBoost classifier estimates which detected curves
would be annotated in the wider dataset. A real curve can be absent from the
annotations there, even inside an evaluation zone. Treating every such pixel
as background during detector training would teach inconsistent labels.

| Stage | Status |
|---|---|
| Extracted files → windows → masks | Implemented. Wrap handling is provisional. |
| Window → individual masks, scores and features | Implemented. Synthetic CPU checks include a 1,600 × 450 forward/backward pass, resumption and export. |
| Windows → complete zone | Overlapping prediction files are available. Submission reconstruction uses aligned scoring windows. |
| Entire scan → tracks → selected curves → submission | Implemented and scored with Curve-PQ. |

The initial environment is Windows, Python 3.12.3 and 16 GB RAM. GPU targets
are Kaggle and Colab Pro. Keep reusable logic in [the package](src/chartline/)
and notebooks as entry points. Inspection of the raw collection is complete.
The workflow starts at notebook 02 and uses notebook diagnostics and focused
smoke checks. Keep competition data and experiment artifacts outside Git.

## Data selection and evaluation boundaries

- The detector pool consists of 336 manually reviewed zones, predominantly
  individual tracks across about 20 visual categories. The observed minimum,
  mean and maximum counts are 1, 3 and 15 curves per zone. The observed window
  maximum is 15. Wider scans can exceed this.
- GPU-50 reads the manual zone split in selected_zones_gpu50.csv. The 37
  training zones and 19 validation zones have string visual_style labels for
  diagnostics only.
- GPU-FULL uses the expanded manual split. Exclude 4b due to boundary annotations
  and train on all three style 15 zones to retain the unique layout. Report
  validation separately for shared and unseen images.
- CPU debug deliberately evaluates training windows. A high score establishes
  memorization only. For GPU evaluation, report separately on thick separated
  curves with crossings, thin dense clusters, and one or two curves with rapid
  oscillations. Inspect merging, fragmentation, identity switches and missed peaks.
- Use batch 2 (500 images) alone for classifier fitting and local validation. Proposed
  split: hold out entire image IDs before generating classifier rows. For
  independent validation, exclude every GPU-FULL training and checkpoint
  selection image from the holdout. Prefer detector-unseen images for fitting
  too. Check remaining well and positive counts before choosing a fraction.
  Report detector-seen diagnostics separately. Keep every window of each
  image together. Fit thresholds on development wells only.

### Storage and deployment

Local free space is 30 GB. Stream one well and one inference window at a
time. Keep the existing TIFF ZIP, compact simplified source-coordinate
polylines and per-candidate features. Release dense masks after reconstruction
and pooling. Save only selected diagnostic masks. Estimate total bytes from
a pilot before exporting the batch. Reserve space for temporary TIFFs.
Run final competition test inference entirely on Kaggle. Attach frozen
GPU-FULL best.pt, classifier, feature schema, thresholds and matching code.
Read test TIFFs and sample_submission.csv without using evaluation zones.
Stream one row per sample ID to submission.csv, validate the competition
limits and package that single CSV as submission.csv.zip.

## Preprocessing and geometry

See [local file formats](data/README.md), [reader](src/chartline/data/reader.py)
and [rasterizer](src/chartline/data/masks.py).

1. Resolve the selection CSV against annotation rows once per training session.
   Keep image IDs as strings. Zone IDs are zero-based offsets into the original
   rectangle list. Curve IDs are pairs of image ID and original polyline index,
   assigned before clipping. Curves may belong to several zones. Allow repeated
   supervision in overlapping crops. Derive counts from active IDs.
2. Use top-left source pixel coordinates, x rightward and y downward. Interpret
   rectangles as half-open bounds and check alignment against the reference PNG.
   Intersect rectangles with the TIFF bounds first. Reject an empty intersection.
   Keep curve coordinates in the original image frame. Crop the clipped width with no margins, noise exclusion, calibration or
   resizing. Preserve colors, printed grids, fills and text. Composite alpha
   over white and expand grayscale to RGB.
3. Build windows and targets on demand. The single-process reader keeps one
   opened image, which Pillow may fully decode. It supports extracted TIFFs
   and CSV globs. ZIP reading and temporary extraction are deferred. The PNG
   is a visual cross-check only because it lacks curve identity.
4. Preserve original simplified polylines. Inspect discontinuities before
   drawing straight segments. Rasterize directly into each window with
   a nominal three-pixel binary stroke, independent of printed thickness.
   For future geometry and scoring, sample at approximately one-pixel
   Euclidean intervals along segments. Sampling once per row loses nearly
   horizontal excursions.
5. Follow the continuous annotated trajectory across invisible dashes and
   dots. Break at explicit nulls. A coordinate jump can also represent a wrap.
   Currently skip segments with both x endpoints within the zone, horizontal
   displacement at least 70% of zone width and vertical displacement at most
   10 px. Notebook 02 reports candidates. Set `wrap_fraction: null` to disable.
   Preserve both sides in one instance. Plotting bounds differ from zone
   bounds, curves may terminate, and rapid excursions may resemble wraps.
   Check representative examples and the official scorer before choosing
   how to serialize jumps. Avoid unconditional circular padding.
6. Keep separate binary masks for all visible instances and their union for
   semantic supervision. Overlaps count in every relevant mask. Empty windows
   are supported. Normalize RGB to [-1, 1], pad right and bottom with white
   to multiples of eight, then crop logits to valid dimensions before loss,
   metrics and export. This excludes padding without a separate validity array.

### Vertical sampling

[Sampling implementation](src/chartline/data/sampling.py). The standard
height is 1,600 rows. Keep shorter zones at native height. Repetition in
long logs motivates a bounded number of training windows per zone.

| Mode | Position rule |
|---|---|
| CPU initial overfit | Image `2b4bdd31`, zone 2, one window centered at 50%. Move the center to include an intersection if useful. |
| CPU multi-window | Set `fixed_center` to null in a fresh run. CPU jitter stays zero. |
| Up to 8,000 rows without a fixed center | Cover the zone with evenly spaced starts including both ends. |
| Longer zones, GPU training | Five centers at 5%, 25%, 50%, 75%, 95%. Uniform deviations in percentage points of ±2, ±12, ±12, ±12, ±2. |
| Sampled validation | Same anchors with no jitter. |
| Legacy notebook 05 zone inference | Stride 1,200 with 400 rows of overlap. Shift the final window to end exactly at the boundary, increasing overlap if needed. |

Clamp windows to the zone. Training enforces at least half a window between
long-zone starts. Randomize with seed plus epoch. Small outer deviations
retain informative ends. Training windows need no common overlap. Fixed
sampling can miss regions, so include full-coverage evaluation later.

### GPU-FULL inputs and sampling

Use [GPU-FULL.ipynb](notebooks/GPU-FULL.ipynb) with the private code bundle
built by `python scripts/package.py`, extracted batch 2 TIFFs,
`train_curves_b02.csv` and the following two files. Each CSV must appear once
under Kaggle inputs. Both can share one private dataset.

| File | Authority and usage |
|---|---|
| `selected_zones.csv` | Sole source for membership, `split` (train or val) and `visual_style`. Removing five style 4b zones leaves 331 zones, 250 train and 81 validation. Image `1c689a3d` supplies all three style 15 training zones. |
| `outputs/zone_analysis/zones.csv` | Reuse the original 336 rows from notebook 08. Join training rows on string `image_id` and integer `zone_id` for `within_8px`. Ignore its split and style columns. No need to upload `styles.csv`. |

Visual styles are approximate human groupings. Example suffixes such as
`10_2` denote another example of `10`. Keep `10b` distinct. Use canonical
strings in the selection CSV. Some styles occur on a single image, so
different zones of one image may span both splits. Overlapping zones may
even share curves. Use the unseen-image results to assess generalization.

Style 1 accounted for about 42% of natural training windows in the initial
analysis and usually has one or two curves. Style 4 often has tightly packed
curves crossing at shallow angles. Styles 3 and 10 generally have more
separation. The [mixture](src/chartline/data/mixture.py) balances common
layouts and difficult geometry while limiting repetition of rare examples.

| Share before capping | Training window allocation |
|---|---|
| 60% | Proportional to each zone's natural window count. |
| 25% | Allocate to styles proportional to the square root of their natural window counts, then proportionally to windows within each style. |
| 15% | Proportional to natural windows among zones with `within_8px >= 0.50`. This proximity statistic concerns neighboring curves and is independent of the scoring tolerance. |

Cap each zone's expected count at three times its natural count and
redistribute excess proportionally among uncapped zones. Systematic rounding
preserves the epoch size. Group windows by zone for TIFF reuse. A zone can
be skipped or repeated in one epoch. Validation uses all fixed sampled
windows without reweighting. The reviewed geometry gives 1,032 training
windows (129 updates) per epoch and 347 validation windows. Check the
notebook's counts after clipping against actual TIFF dimensions.

## Network and design rationale

The [ChartLine paper](https://doi.org/10.3390/s24217015), particularly
Sections 3 and 4.6, motivates spatial-sequence fusion (SSF), channel
multi-head attention (CMA), multiscale fusion and foreground imbalance
experiments. Its pixel F-scores cannot establish instance separation.
Our [network](src/chartline/models/chartline.py) adapts those ideas.

| Component | Baseline |
|---|---|
| Encoder | Residual blocks with two 3 × 3 convolutions, GroupNorm, ReLU and max pooling. Channels 16, 32, 64, 128 at strides 1, 2, 4, 8. |
| SSF | At strides 4 and 8, shared 3 × 3 convolution, row and column BiLSTMs with C/4 hidden units per direction, concatenation and residual channel MLP. |
| CMA and feature pyramid | Four channel attention heads, residual fusion, 1 × 1 projections and bilinear top-down addition. |
| Pixel decoder | 32 full-resolution features per pixel and one semantic logit. |
| Query decoder | 20 learned 128-dimensional queries, three transformer layers, four heads, 512-wide feed-forward layers, dynamic 2D sinusoidal positions. Cross-attention uses strides 8, 4, 8. |
| Instance outputs | Each query yields an existence logit, a 128-value embedding and a projected 32-value mask vector. Dot products with pixel features give independent mask logits. |

The shallow pyramid preserves thin clustered lines and sharp oscillations.
Vertical recurrence models progression with depth. Horizontal recurrence
helps with neighboring curves and excursions. Global queries can associate
disconnected parts. Independent sigmoids allow coincident masks. GroupNorm
supports one-window batches. Twenty queries leave headroom above the observed
15. Training raises an error if the window exceeds capacity.

GPU-FULL starts from scratch with the GPU-50 network, matching and losses.
The changes concern training data, sampling, monitoring and recovery.
Gridlines, labels and track borders are background. They receive no dedicated
queries. A query's existence probability and its per-pixel mask probabilities
answer different questions. An unmatched query can produce a sharp duplicate
mask even at very low existence probability because only matched queries
receive direct mask supervision. Query indices carry no stable curve identity.

## Matching and training objectives

[Matcher](src/chartline/training/matcher.py) and [losses](src/chartline/training/losses.py)
operate per window. Hungarian assignment matches every target to one unique
query without a minimum similarity cutoff. Assignment is outside autograd.
Pairwise matrix products avoid a queries × curves × height × width allocation.

- Cost = 5 × soft Dice loss + 2 × mean binary cross-entropy (BCE) − existence
  probability. Adding a constant one to every pair leaves assignment unchanged.
  Soft Dice loss is `1 − (2 Σpg + 1)/(Σp + Σg + 1)`.
- Semantic loss = Dice + BCE against the union. Instance loss = mean of
  5 × Dice + 2 × BCE over matched pairs. Empty windows have zero instance loss.
- Existence loss = weighted mean BCE across all queries. Matched positives
  weigh 1 and unmatched negatives weigh 0.1. Unmatched masks receive no direct
  mask loss. Total loss sums semantic, instance and existence terms.
- Default `focal_gamma: 0` keeps BCE. A positive gamma multiplies segmentation
  BCE by absolute probability error raised to gamma for both segmentation
  heads. Matching and existence retain ordinary BCE.
- Avoid smoothness and curvature penalties. They suppress legitimate rapid
  oscillations and jumps. The four-pixel scoring tolerance does not justify
  widening targets to nine pixels, especially for neighboring curves.

## Training, validation and recovery

[Profiles](configs/) override [defaults](configs/default.yaml). Notebook
overrides apply last. The [trainer](src/chartline/training/trainer.py) uses
AdamW, weight decay 0.0001 and gradient norm clipping at 1.0. One window per
forward pass keeps variable widths independent. Accumulate gradients and
flush partial batches at epoch end. Count successful optimizer updates.

| Setting | CPU debug | GPU 50 zones | GPU full training split |
|---|---:|---:|---:|
| Effective batch target | 1 | 8 | 8 |
| Maximum updates | 500 | 2,000 | 8,000 |
| Peak learning rate | 0.001 | 0.0003 | 0.0003 |
| Warmup updates | 0 | 100 | 400 |
| Schedule | Constant | Cosine | Cosine |
| Mixed precision | Off | On | On |
| Validation and saving interval | 25 | 100 | 100 |

GPU warmup rises from a 0.00001 baseline, then cosine decay ends at
0.000003. GPU-FULL targets 8,000 successful updates, about 62 epochs.
Use a single Kaggle GPU execution with Save Version → Save & Run All.
The nine-hour soft limit starts in the first code cell, including setup,
pauses and scheduled validation. This leaves about one hour for finishing
within a 15-hour cumulative target after five hours already used. The trainer
checks time between updates and after validation. Final validation, saving
and export can run past the limit. A platform interruption can prevent export.
Performance-based early stopping remains deferred.

1. Use notebooks 02 and 03 to verify crops and overfit one representative
   window, ideally three or four intersecting curves. Check that the count
   error approaches zero and each identity survives crossings. Repeat on a
   cluster and a rapidly oscillating example before costly GPU runs.
2. Use 04 for fresh validation and 06 for saved diagnostics. Threshold
   existence and pixels at 0.5. Track direct semantic Dice, combined instance
   union Dice, precision, recall and absolute count error. Union metrics can
   hide splits and merges.
3. In [validation metrics](src/chartline/evaluation/metrics.py), maximize hard
   mask Dice with a fresh one-to-one assignment. Per-window `instance_score`
   equals twice the sum of paired Dice divided by predicted plus true counts.
   Both empty scores 1. Average windows equally. Higher is better. The
   `instance` column is the matched training loss, where lower is better.
   Training losses describe the latest optimizer batch. Validation loss
   averages all sampled windows.
4. In `outputs/<run>/`, preserve config, split, history and the first validation
   window panel at each check. Save `last.pt` each time and `best.pt` on strict
   improvement in mean instance score. Both store weights, optimizer, scaler,
   config, split, RNG and progress. Resume from last with unchanged data.
   Epoch and offset recreate sampled order. The schedule follows update count,
   so changing the budget changes future rates. Fine-tune weights in a fresh
   run with a new optimizer. Notebook 06 can archive checkpoints and diagnostics
   to persistent storage before a cloud session ends.

### GPU-FULL monitoring and recovery

- Progress prints after the first update and every ten updates. Treat the
  remaining-time estimate as provisional until validation has run. Full
  validation runs every 100 updates and at the final stop.
- In `history.csv`, unprefixed validation scores average windows. The
  `style_` columns average style means equally. The `shared_` and `unseen_`
  columns group validation windows by whether the image occurs in training.
  Signed count error is predicted minus true. Exact count accuracy measures
  the fraction of windows with matching counts, irrespective of mask quality.
- Compare `validation_by_style.csv` with expected and cumulative observed
  counts in `sampling_by_style.csv`. Session training and validation seconds
  are separate. See `runtime.txt` for elapsed time and peak allocated memory.
- Keep resumable `checkpoint_002000.pt`, `checkpoint_004000.pt`,
  `checkpoint_006000.pt` and `checkpoint_008000.pt` as reached. Download
  `GPU-FULL.zip` and extract into `outputs/`. Use notebook 06 for histories
  and point notebook 09 at `outputs/GPU-FULL` for query diagnostics.
  For recovery, set `previous` to the extracted run directory with `last.pt`.
  Preserve the selection and sampling distribution. Reset the time allowance
  to the remaining budget because the timer starts anew each session.

### Observed baselines

| Experiment | Instance score | Combined Dice | Interpretation |
|---|---:|---:|---|
| CPU debug, best update 475 | 0.9831 | 0.9852 | Deliberate one-window overfit |
| CPU-02, four unseen windows | 0.7597 | 0.7791 | Same track, training reference excluded |
| GPU-01, update 500 | 0.9859 | 0.9877 | Kaggle pipeline check on the training window |
| GPU-50, final update 2,000 | 0.5675 | 0.7181 | 76 sampled validation windows, mean absolute count error 1.237 |

GPU-50 took about 91 minutes with 2.72 GiB peak allocation. Its instance
score rose from 0.270 at update 300 to 0.508 at 800, then improved more
slowly. These observations describe one run. GPU-FULL changes the validation
population and cost per check. Compare common windows for model comparisons.

CPU-06 through CPU-11 often predicted three curves regardless of true count
after one-window training. Notebook 07 shows grid and border false positives,
missed thin grayscale lines and poor transfer to wraps and dense clusters.
GPU-50 diagnostics also showed merged trajectories, duplicate queries and
plausible low-confidence curves. Inspect masks alongside scores before
changing thresholds. A good union mask can still hide poor separation.

## Prediction and downstream work

Notebook 05 [exports](src/chartline/inference/predictor.py) one NPZ per
window with source bounds, semantic and individual probabilities, existence,
query embeddings and mask-weighted pixel feature means and standard deviations.
Pooling keeps pixels above the configured threshold. The 128 query values,
32 means, 32 standard deviations and one confidence give 193 diagnostic values. The classifier omits pooled standard deviations.
Pooling discards spatial order. Validate feature stability across windows.

The NPZ retains all 20 queries. The 0.5 existence cutoff is a validation
baseline. For classifier candidate generation, test more permissive thresholds
against candidate recall, duplicates and processing cost. Keep confidence
as a feature. A downstream classifier can reject extra proposals but cannot
recover a curve that was discarded or separate a merged mask on its own.

### Track detection and geometry evaluation

The [CPU detector](src/chartline/tracks/) uses the printed grid observed
throughout the inspected collection. Long horizontal strokes can identify
borderless tracks. It measures ink, vertical ruling, horizontal endpoints
and local grid spacing in 1,600-row bands every 800 rows. Dynamic programming
selects plausible cuts within each grid span. Compare neighboring bands by
horizontal intersection over union, allow short interruptions, then use
median boundaries with 8 px margins. Three supporting bands normally make
a persistent track. Weak candidates, alternative splits or merges and 900 px
fallback crops with 150 px overlap are secondary. Confidence is heuristic.

A chart can contain several inference tracks. Tracks can start or terminate
independently. Section counts coalesce nearby band transitions for layout
features only. Raw crops may overlap around changes. Section ID and horizontal
rank use the longest local interval for each track. Retain image geometry,
color, texture and content proxies, counts, coverage and detection confidence.
Lithology strips, text and fill statistics are approximate. The classifier uses the feature subset listed below.
Keep coordinates and compute ratios for operations. Original zones are
unavailable at test time and must stay out of classifier features.

The [evaluation](src/chartline/tracks/evaluation.py) samples original straight
segments at 1 px arc-length intervals, splits on nulls, clips to rectangle
unions inside each aligned window and drops runs with fewer than 50 samples there. It does
not infer wraps for scoring. Verify clipping and gap semantics with the
official kernel. For each curve in each source-aligned window, coverage uses
the union of crops and containment uses the best single crop. Report the
fraction contained at 95%, missed below 50%, and fragmented with at least
98% coverage but under 95% containment. Average curves within windows, then
windows within wells, then wells. Capacity flags use over 20 annotated
curves in any one crop per window. Missing annotations can hide saturation.
Initial goals are 99% mean coverage, 98% contained, at most 0.5% missed,
1% fragmented and zero fully missed annotated wells. Inspect merged tracks
visually because a full-width crop can score perfectly on containment.

### From masks to candidates

GPU-FULL best at update 5,700 scored 0.6503 instance Dice on 347 validation
windows. This measures masks. The competition evaluates selected polylines.

1. Notebooks 13 (Kaggle test) and 14 (Colab batch 2) use detected tracks and
   source-aligned windows of 1,600 rows. The test run uses secondary tracks
   as fallback and a permissive existence threshold of 0.10. Query IDs are
   local to a forward pass.
2. [Reconstruction](src/chartline/inference/reconstruction.py) finds horizontal
   mask runs, selects paths by dynamic programming and preserves horizontal
   turns. It can extract up to three paths per query. A null separates
   disconnected pieces. Cache source-pixel points, metadata and features
   per well so classifier experiments can reuse the same proposals.
3. [Deduplication](src/chartline/classifier/dedup.py) compares proposals within
   a well and window across tracks. Rank by existence, mask confidence,
   semantic confidence and continuity with weights 0.4, 0.3, 0.2 and 0.1.
   Suppression requires compatible stroke styles, RGB distance at most 45
   and at least 90% of samples within 2 px in **both** directions. A solid
   and a dashed curve may coincide for long stretches. Keep distinct known
   styles and avoid additional suppression based on partial overlap.

### Classifier feature groups

[Feature extraction](src/chartline/inference/features.py) produces 226 numeric
fields per candidate. [Classifier preparation](src/chartline/classifier/training.py)
adds the reconstruction metadata field `branch`. The table partitions the 227
inputs by purpose. CB-2 uses the first eight groups (67 fields). CB-1 and
CB-18 also use both learned vectors (160 more). The reduced set still uses
ChartLine confidence estimates.

| Group | Count | Fields or expansion |
|---|---:|---|
| Image context | 10 | Prefix `image_` on `width`, `height`, `aspect_ratio`, `color_diversity`, `colored_fraction`, `is_grayscale`, `large_color_area_fraction`, `lithology_photo_fraction`, `mean_saturation`, `text_like_fraction` |
| Relative track layout | 2 | `independent_tracks`, `relative_horizontal_rank` |
| Detection confidence | 3 | `existence`, `mask_confidence`, `semantic_confidence` |
| Curve geometry and signal | 10 | `length_px`, `amplitude_px`, `oscillations`, `frequency`, `periodicity`, `period_rows`, `vertical_fraction`, `gap_count`, `continuity`, `row_coverage` |
| Stroke appearance | 14 | `red`, `green`, `blue`, `hue`, `saturation`, `value`, `dominant_color`, `thickness_px`, `ink_fraction`, `median_ink_run_px`, `is_solid`, `is_dashed`, `is_dotted`, `is_unknown` |
| Track composition within the window | 23 | `curve_count`, `color_count`, seven `track_fraction_*` color shares, nine `track_mean_*` values and five `track_std_*` values |
| Curve relative to its neighbors | 4 | `median_x_rank`, `frequency_rank`, `nearest_curve_distance`, `overlap_with_other_curves` |
| Reconstruction order | 1 | `branch` is the zero-based path extraction order within a query |
| Query embedding | 128 | `query_0` through `query_127` |
| Mask-pooled pixel features | 32 | `pooled_0` through `pooled_31`, the mask-weighted means |

- **Scope.** Peak simultaneous primary tracks approximate independent tracks.
  Image dimensions are inputs. Absolute track bounds, identifiers, evaluation
  zones and manual `visual_style` are excluded. The classifier infers visual
  context from the scan and nearby curves.
- **Appearance and signal.** Sample original RGB pixels along curve normals
  within 5 px because continuous training masks obscure dashes and thickness.
  Style flags are heuristic. Frequency estimates cycles per 1,600 rows from
  extrema. Spectral periodicity uses the longest continuous piece.
- **Composition.** Compute context before classifier filtering and cross-track
  deduplication. Within a track window, count same-color traces within 1 px
  on at least 95% of their union of rows once for context. Color shares use
  red, yellow, green, cyan, blue, magenta and neutral. Means and standard
  deviations cover RGB, saturation and thickness. Means also cover all four
  style flags. Reconstruction artifacts can inflate the candidate count.
- **Neighbors.** Ranks start at one and average ties. Distance is the median
  nearest horizontal separation on shared rows, with −1 for no neighbors.
  Overlap is the fraction of rows within 4 px of another curve.

### Labels, selection and scoring

The batch 2 classifier split has 250 training, 32 validation and 30 holdout
wells. Training samples windows. Validation and holdout use the full eligible
window sets. Each training row receives weight proportional to the inverse
square root of its well's eligible candidate count, normalized to mean one.

[Notebook 15 labels](src/chartline/classifier/labels.py) use deduplicated
candidates clipped to annotated zones in scored windows. Exclude candidates
that disappear after clipping and windows without eligible truth. Zero out
pair scores below 0.5 before Hungarian assignment for training. A matched
candidate gets label 1 and its assigned F-score. Other eligible candidates
get zero for both targets, including real curves omitted by annotators.

[Official Curve-PQ](configs/metric.py) uses `score_per_well` with `chunk=1600`
and `weighted=False`. Resample at 1 px, clip to the zone union within each
aligned window and drop runs shorter than 50 samples. Match one-to-one
by maximum total F with 4 px tolerance, then count assigned pairs with
F ≥ 0.5. This order differs from training. Divide summed accepted F by
half the combined prediction and truth count. Average scored windows within
each well, then average wells equally.

### Submitted models and results

CB-1 and CB-2 estimate annotation eligibility with CatBoost classification.
CB-18 regresses assigned F, clipped to [0, 1] at prediction. Average component
scores equally before smoothing, then retain scores at or above the threshold.

| Submission | Components | Smoothing | Threshold | Batch 2 holdout | Public Curve-PQ |
|---|---|---|---:|---:|---:|
| CB-19 | CB-2 | Standard | 0.35 | 0.7255 | **0.7044** |
| CB-20B + PP-2C (Hybrid-AS) | CB-2, CB-18 | Adaptive | 0.35 | 0.7289 | 0.7013 |
| CB-13 | CB-1 | Standard | 0.40 | 0.7295 | 0.7001 |
| CB-20C (Triple-WS) | CB-1, CB-2, CB-18 | Standard | 0.40 | **0.7297** | 0.6972 |

Thresholds reflect [the original notebook 26](https://github.com/shchipts/working_env/blob/research-v1.0/notebooks/26_colab_holdout.ipynb).
[Standard smoothing](src/chartline/classifier/smoothing.py) links mutual,
unambiguous matches across adjacent windows in the same track using color,
style, thickness and endpoint continuity. For chains of at least three,
blend each score with the chain median at equal weights.
[PP-2C](https://github.com/shchipts/working_env/blob/research-v1.0/src/chartline/classifier/adaptive.py) uses median weight
`0.75 * clip(1 - 2 * std(scores), 0, 1)` so inconsistent chains contribute
less. Against standard CB-20B it improved 10 holdout wells and tied 20.

[Notebook 27](https://github.com/shchipts/working_env/blob/research-v1.0/notebooks/27_kaggle_ensembles.ipynb) writes each ensemble
independently. Reuse curve slots across distinct windows with null separators.
This preserves local matches without claiming a continuous physical identity
across the well. Check the sample IDs, 300 curves and 5 million points per
well, coordinate limit of 1 million and curve length limit of 2 million px.

### Oracle evaluation and research priorities

The [selection oracle](src/chartline/classifier/oracle.py) uses annotations
to choose among fixed deduplicated trajectories. On the 32 validation wells
it achieved 0.853516 versus 0.757038 for standard CB-20B. The 0.096478 gap
measures potential from better selection on those candidates. The remaining
gap to 1 includes missed tracks, merged masks and reconstruction errors.
This experiment cannot attribute the loss to ChartLine alone.

1. **Track detection and ChartLine.** Compare detected crops and annotated
   crops at identical depths. Measure containment, missed curves, query
   saturation and instance separation for dense clusters and double curves.
2. **Candidate generation.** Measure mask coverage first, then compare oracle
   Curve-PQ before and after deduplication on reconstructed polylines.
   Vary query cutoffs, path count and fragment handling one at a time.
   Track candidate volume, recall, runtime and final classifier Curve-PQ
   together to identify when extra proposals help.
3. **Generalization.** Public and holdout rankings reversed across the four
   submissions. This limits confidence in small differences on batch 2.
   Group splits by well, check detector training overlap, stratify by style
   and density, and reserve an untouched batch for external evaluation.
   The current holdout informed model selection.

## Deferred experiments

Keep the split, representative windows and update budgets fixed when comparing
variants. Record settings, memory, throughput, per-group metrics and observed
failure modes. Prioritize fewer identity switches, merges and fragments and
higher held-out Curve-PQ.

| Question | Planned comparison or trigger |
|---|---|
| Sparse foreground | Compare Dice + BCE with focal modulation. Test semantic-only, then both heads. Semantic-only needs separate switches. Check the paper's ImDice and ImBCE equations before reproducing its hybrid loss. |
| Close curves and tolerance | Compare 3 px targets with 1 px and Gaussian targets around σ = 1 px. Measure recall at 1, 2 and 4 px. Evaluate a 4 px tolerant loss and matching cost separately while retaining precise localization. |
| Missing segments | Try target-aware vertical coverage only if gaps persist. It cannot verify horizontal location. Consider multiplicity supervision and an auxiliary 8-channel discriminative embedding head. Supervise embeddings only where exactly one mask is active. |
| Model cost | Ablate CMA, SSF scales and directional capacity. Compare dilation or deeper/asymmetric pooling if context is inadequate. Benchmark CPU and GPU before increasing query capacity. |
| Generalization | If time permits, test mild brightness, contrast, saturation, gamma, noise and blur. Preserve meaningful hues. Current sampling already varies vertical position. No resizing, flipping, geometric distortion or synthetic occlusion in the baseline. |
| Broader inference | Investigate verified empty windows, confidence calibration and larger query counts if false detections or saturation warrant it. Never assume unannotated areas are empty. Defer dedicated attribute heads until image-based estimates are evaluated. |
| Training operations | Evaluate early stopping, persistent cloud storage and caching after throughput measurements. Reassess excluded 4b annotations before any expanded fit. Reserve a fresh holdout before further model selection. |
