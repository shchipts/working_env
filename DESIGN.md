# Wellbore curve recognition design

This document records the decisions behind the implementation through commit
`4bdef51`. Update it when a decision changes. For an individual experiment,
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
| Entire scan → tracks → selected curves → submission | Planned. Real-data accuracy, official scoring and GPU throughput still need measurement. |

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
- Group by image ID before sampling. The GPU reader shuffles sorted image IDs
  with seed 42 and holds out roughly 15% of **images**. Zone counts vary.
  Supply the same full selection to both GPU profiles for a fixed holdout.
  The 50-zone limit applies after splitting. The code samples randomly.
  The intended representative 50-zone subset still needs category review or
  an explicit training list applied after the split.
- CPU debug deliberately evaluates training windows. A high score establishes
  memorization only. For GPU evaluation, report separately on thick separated
  curves with crossings, thin dense clusters, and one or two curves with rapid
  oscillations. Inspect merging, fragmentation, identity switches and missed peaks.
- The classifier plan uses original batches 1–11 for fitting and batch 12 for
  validation. This is separate from the detector split. Before claiming an
  independent end-to-end batch 12 score, exclude those wells from detector
  fitting too. The current reader does not enforce batch exclusion. Use
  out-of-fold predictions or exclude detector training wells from classifier
  fitting to avoid leakage.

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
   Crop the exact zone width with no margins, noise exclusion, calibration or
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
| Complete zone inference | Stride 1,200 with 400 rows of overlap. Shift the final window to end exactly at the boundary, increasing overlap if needed. |

Clamp windows to the zone. Training enforces at least half a window between
long-zone starts. Randomize with seed plus epoch. Small outer deviations
retain informative ends. Training windows need no common overlap. Fixed
sampling can miss regions, so include full-coverage evaluation later.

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
| Validation and saving interval | 25 | 100 | 250 |

GPU warmup rises from a 0.00001 baseline, then cosine decay ends at
0.000003. With 250 windows, the 50-zone run takes 32 updates per epoch.
Short zones reduce this. Training stops at the update budget with a final
validation. Automatic early stopping is deferred.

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

## Prediction and downstream work

Notebook 05 [exports](src/chartline/inference/predictor.py) one NPZ per
window with source bounds, semantic and individual probabilities, existence,
query embeddings and mask-weighted pixel feature means and standard deviations.
Pooling keeps pixels above the configured threshold. The 128 query values,
32 means, 32 standard deviations and one confidence give 193 candidate features.
Pooling discards spatial order. Validate feature stability across windows.

Planned steps follow in dependency order.

1. **Track detection.** Start with blank columns, ink density, line continuity,
   grid periodicity and texture across neighboring windows. Favor coverage.
   Compare against original zones and annotated curve recall. Use overlapping
   horizontal crops where layout is uncertain. Whole-image windows can exceed
   query capacity and include unfamiliar photos and tables.
2. **Reconstruction.** Match instances across the 400-row overlap using mask
   agreement, trajectory, direction, appearance and optionally embeddings.
   Query indices are local. Deduplicate overlapping zones, recover centerlines
   in source coordinates and keep disconnected pieces together. Preserve short
   fragments until stitching. Aim for 1–2 px localization and test simplification
   around 0.5–1 px.
3. **Official evaluation.** Verify against competition metric.py and its
   native kernel. The supplied description specifies 1 px arc-length resampling,
   evaluation-zone clipping, dropping pieces under 50 px, precision and recall
   within 4 px and one-to-one matches at F ≥ 0.5. Score each eligible 1,600-row
   window as sum of matched F divided by matches plus half of misses and
   spurious predictions. Average eligible windows then wells. Confirm gap and
   wrap behavior before submission. The checkpoint score is only a proxy.
4. **Quality and features.** Flag annotation mismatches using overlays and
   distance coverage. Measure scan and region dimensions, layout, color,
   grids, photos and textures. Estimate curve color, style, thickness, length,
   amplitude, frequency, periodicity, gaps and neighbors. Exclude artificial
   wrap transitions from appearance and oscillation estimates.
5. **Selection.** Train a binary GradientBoosting model per candidate using
   inference-available features. Ground truth supplies labels only. Match in
   valid zones using official geometry. Negatives include artifacts and genuine
   unselected curves. Outside-zone labels are unknown. Start with original
   zones and later reproduce automatic track extraction during training.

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
| Training operations | Evaluate early stopping, persistent cloud storage and caching after throughput measurements. Consider a final all-336 fit only after locking evaluation results and accounting for classifier holdout leakage. |
