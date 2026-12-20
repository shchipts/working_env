# Wellbore curve recognition design

This document records the decisions behind the implementation through GPU-FULL and CPU track detection. Update it when a decision changes. For an individual experiment,
use its saved `config.yaml`, `split.csv`, history and code revision to reproduce
the run. See the [README](README.md) for installation and notebook commands.

**Core invariant:** one annotated curve keeps one identity across intersections,
gaps, wraps, windows and overlapping zones. Its mask can have disconnected
parts. Two different curves may occupy the same pixel.

## Scope and evidence

The detector learns to trace all curves in manually selected, fully annotated
tracks. A later GradientBoosting classifier will estimate which detected curves
would be annotated in the wider dataset. A real curve can be absent from the
annotations there, even inside an evaluation zone. Treating every such pixel
as background during detector training would teach inconsistent labels.

| Stage | Status |
|---|---|
| Extracted files → windows → masks | Implemented. Wrap handling is provisional. |
| Window → individual masks, scores and features | Implemented. Synthetic CPU checks include a 1,600 × 450 forward/backward pass, resumption and export. |
| Windows → complete zone | Overlapping prediction files are available. Identity matching and polyline reconstruction remain open. |
| Entire scan → tracks → selected curves → submission | CPU track detection implemented. Selection and submission planned. Window metrics are available. End-to-end scoring remains open. |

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
- GPU-50 reads the manual zone split in selected_zones.csv. The 37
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
built by `python scripts/package_gpu01.py --gpufull`, extracted batch 2 TIFFs,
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
32 means, 32 standard deviations and one confidence give 193 candidate features.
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
Lithology strips, text and fill statistics are approximate. Track classifier
inputs include color, relative layout, confidence and candidate status.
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

### Next stages

1. **Inference.** GPU-FULL best at update 5,700 scored 0.6503 instance Dice
   on 347 validation windows. Begin with that checkpoint. Compare original
   zone crops with primary and combined detected crops on identical depths.
   Intersect each track with source rows [1600k, 1600(k+1)) without vertical
   overlap. Measure geometric candidate recall and cost. Current notebook
   05 still uses the earlier overlapping zone scheme.
2. **Hybrid reconstruction (planned).** Use probability-weighted centers
   on unambiguous rows. Trace skeleton branches on complex stretches and
   use dynamic programming to choose paths using mask confidence and
   continuity. Preserve horizontal excursions and use nulls for real gaps.
   Preserve identities inside each scoring window.
   Deduplicate overlapping proposals and extract source-pixel centerlines.
   Associate neighboring pieces within each track using color, dash style,
   thickness and endpoint continuity, allowing unmatched pieces and null
   gaps. Do this before classification to aggregate appearance and reduce
   the risk of exceeding 300 curves per well. Validate at most 5 million
   points per well, coordinates up to 1,000,000 and length at most 2,000,000
   px per curve. Restrict IDs to sample_submission.csv. Query IDs are local.
3. **Official evaluation.** Use [metric.py](configs/metric.py) with
   score_per_well(..., "id", details=True, chunk=1600, weighted=False).
   score_well alone defaults to whole-well matching. Resample each part at
   unit arc length including its endpoint. Clip to the union of rectangles
   intersected with each aligned window, using inclusive bounds. Discard
   each contiguous run below 50 samples here, then pool surviving parts
   of one curve ID. Nulls prevent bridges but preserve identity. Coordinate
   jumps without nulls draw straight segments. Maximize total F (4 px
   tolerance) before filtering assigned pairs at F ≥ 0.5. Average eligible
   windows equally within wells, then eligible wells equally. Notebook 11
   uses inclusive scoring bounds and half-open TIFF crop bounds. Its output and checkpoint Dice are proxies for Curve-PQ.
4. **Quality and features.** Flag annotation mismatches using overlays and
   distance coverage. Measure scan and region dimensions, layout, color,
   grids, photos and textures. Estimate curve color, style, thickness, length,
   amplitude, frequency, periodicity, gaps and neighbors. Exclude artificial
   wrap transitions from appearance and oscillation estimates.
5. **Selection.** Train a binary GradientBoosting model per candidate using
   inference-available features. Ground truth supplies labels only. Match in
   valid zones using official geometry. Negatives include artifacts and genuine
   unselected curves. Outside-zone labels are unknown. Use automatic tracks for fitting and inference. Exclude training tracks
   outside original zones and label eligible portions only.

### Classifier feature design

Use only the number of structurally independent tracks among track-count
features. Candidate, rectangle and inference window counts are diagnostics.
Use image and track context to capture visual style implicitly. Manual
`visual_style` supports sampling and diagnostics only. No explicit style
classifier is planned. Keep original evaluation zones for clipping and label
assignment even when a zone contains multiple tracks.

- Measure color, stroke thickness and solid, dashed or dotted appearance
  from original RGB pixels along each candidate. The continuous supervision
  mask bridges dashes and uses a fixed stroke width, so it loses these cues.
- Describe the composition of the whole track before annotation selection.
  Include candidate count and the distribution of colors, thicknesses and
  line styles across candidate curves. Deduplicate repeated proposals first.
- Add the four agreed relative features within each track, `median_x_rank`,
  `frequency_rank`, `nearest_curve_distance` and `overlap_with_other_curves`.
  Combine these with image, relative track layout, curve geometry and neural features.
  Notebook 12 computes composition per track window before classification.
  Use one-based average ranks for ties. Distance is the median nearest
  horizontal separation on shared rows (-1 without neighbors). Overlap
  is the fraction of candidate rows within 4 px of another curve.
  Count same-color proposals within 1 px on at least 95% of their union
  of rows once for context. Retain all candidates for later selection.
  Use peak simultaneous primary tracks as a proxy for independent tracks.
  Frequency estimates cycles per 1600 rows from extrema. Estimate spectral
  periodicity on the longest continuous piece. Appearance uses normal
  profiles within 5 px, visible ink duty and median ink run lengths.
  Style flags are heuristics. Keep IDs and coordinates outside feature rows.
  With saved tracks, load image_features.csv from the same directory.

## Deferred experiments

Keep the split, representative windows and update budgets fixed when comparing
variants. Record settings, memory, throughput, per-group metrics and observed
failure modes. Prioritize fewer identity switches, merges and fragments and
higher held-out Curve-PQ once reconstruction is available.

| Question | Planned comparison or trigger |
|---|---|
| Sparse foreground | Compare Dice + BCE with focal modulation. Test semantic-only, then both heads. Semantic-only needs separate switches. Check the paper's ImDice and ImBCE equations before reproducing its hybrid loss. |
| Close curves and tolerance | Compare 3 px targets with 1 px and Gaussian targets around σ = 1 px. Measure recall at 1, 2 and 4 px. Evaluate a 4 px tolerant loss and matching cost separately while retaining precise localization. |
| Missing segments | Try target-aware vertical coverage only if gaps persist. It cannot verify horizontal location. Consider multiplicity supervision and an auxiliary 8-channel discriminative embedding head. Supervise embeddings only where exactly one mask is active. |
| Model cost | Ablate CMA, SSF scales and directional capacity. Compare dilation or deeper/asymmetric pooling if context is inadequate. Benchmark CPU and GPU before increasing query capacity. |
| Generalization | If time permits, test mild brightness, contrast, saturation, gamma, noise and blur. Preserve meaningful hues. Current sampling already varies vertical position. No resizing, flipping, geometric distortion or synthetic occlusion in the baseline. |
| Broader inference | Investigate verified empty windows, confidence calibration and larger query counts if false detections or saturation warrant it. Never assume unannotated areas are empty. Defer dedicated attribute heads until image-based estimates are evaluated. |
| Training operations | Evaluate early stopping, persistent cloud storage and caching after throughput measurements. Reassess excluded 4b annotations before any expanded fit. Protect the classifier holdout. |
