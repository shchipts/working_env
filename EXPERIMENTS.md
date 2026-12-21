# ChartLine experiment log

**Best private result — CB-19, 0.7267 Curve-PQ.** The reference pipeline uses GPU-FULL, automatic track detection, reconstructed and deduplicated curves, the 67-feature CB-2 classifier and adjacent-window smoothing. Keep CB-20B + PP-2C as the second reference. It finished 0.0004 behind CB-19.

Device and runtime refer to the stage in each row. The final comparison covers submission generation from cached candidates. Blank runtimes mean no complete timing was recovered for that stage.

GPU-50 and GPU-FULL elapsed times include validation and pauses. Track detection sums the per-image times for 188 wells and excludes coverage evaluation. CatBoost fit times come from `models.csv` and exclude the threshold sweep. TD-2A scores cached candidates on CPU. TD-2B and TD-2C share GPU inference on subdivided crops and CPU scoring.

## Final comparison

| Label | Submitted pipeline | Validation | Holdout | Public | Private | Final decision | Device | Runtime | GitHub commit · Notebook |
|---|---|---:|---:|---:|---:|---|---|---|---|
| CB-19 | CB-2 + standard smoothing | 0.752193 | 0.725483 | **0.7044** | **0.7267** | Selected. Adopt as the reference. | CPU |  | [`e82f801`][ce82f801] · [24][n24] |
| CB-20B + PP-2C | CB-2 and CB-18 + adaptive smoothing | **0.758122** | 0.728897 | 0.7013 | 0.7263 | Selected. Keep as the ensemble reference. | CPU |  | [`0ab2d47`][c0ab2d47] · [27][n27] |
| CB-20C | CB-1, CB-2 and CB-18 + standard smoothing | 0.755866 | **0.729714** | 0.6972 | 0.7240 | Submitted. Leave out of the final pair. | CPU |  | [`0ab2d47`][c0ab2d47] · [27][n27] |
| CB-13 | CB-1 + standard smoothing | 0.754688 | 0.729541 | 0.7001 | 0.7237 | Submitted. Retain for offline comparisons. | CPU |  | [`d031be3`][cd031be3] · [20][n20] |

All four submissions used the same test candidates. Validation covered 32 batch 2 wells and holdout covered 30. The public and private leaderboards covered 30% and 70% of the 1,000 test wells. The private scores span only 0.0030. These results support keeping the simpler classifier but do not establish that embeddings generally hurt performance.

### How to read the tables

- **Metric.** Unless stated otherwise, results are mean validation Curve-PQ across the same 32 wells. Higher is better. The competition matches curves within aligned 1,600-row windows, averages scored windows within each well, then averages wells equally.
- **Thresholds.** Values after @ are candidate score cutoffs. Validation sweeps selected cutoffs. Notebook 26 evaluated frozen settings on the holdout, which then informed model selection. Small differences warrant caution.
- **Decisions.** Adopt means the change is part of CB-19. Keep means a useful alternative or diagnostic. Drop means omit from the reference pipeline. Revisit indicates an inconclusive test or a narrower use worth investigating.
- **Scope.** Each GitHub reference links to an implementation commit on `work` and the notebook at that revision. These references identify the code, not verified execution hashes. The final comparison links to submission notebooks. [Notebook 26][n26] ([`31e2bb6`][c31e2bb6]) records the holdout setup. Labels follow the experiments as run. Gaps in numbering do not imply missing scores. The training sample comprised 250 wells for CatBoost and a separate split of 250 zones for ChartLine.

## 1. Detector training and transfer

Instance score measures mask separation. Combined Dice measures the union of masks. Neither directly measures the final polyline submission. The detector runs used different evaluation populations.

| Label | Experiment | Result | Decision and reason | Device | Runtime | GitHub commit · Notebook |
|---|---|---|---|---|---|---|
| CPU debug | Fit one training window, best update 475 | 0.9831 instance, 0.9852 combined Dice | Keep as a memorization check. | CPU |  | [`0387101`][c0387101] · [03][n03], [04][n04] |
| CPU-02 | Four unseen windows from the same track | 0.7597 instance, 0.7791 combined Dice | Keep as a local transfer check. | CPU |  | [`e5f9f0a`][ce5f9f0a] · [07][n07] |
| CPU-06 | Two curves with prominent grid lines | First window detected 3 instead of 2. Precision 0.249, recall 0.838. | Keep as a grid false-positive example. | CPU |  | [`e5f9f0a`][ce5f9f0a] · [07][n07] |
| CPU-07 | Dense cluster with thinner strokes | 3 predictions for 8 targets in all three windows. | Revisit separation and stroke-width diversity. | CPU |  | [`e5f9f0a`][ce5f9f0a] · [07][n07] |
| CPU-08 | High-frequency curve | 3 predictions for 1 target in all five windows. | Keep as an over-detection test. | CPU |  | [`e5f9f0a`][ce5f9f0a] · [07][n07] |
| CPU-09 | Wrapping curve | Instance scores 0.072–0.111 over five windows. | Revisit wraps and grid confusion. | CPU |  | [`e5f9f0a`][ce5f9f0a] · [07][n07] |
| CPU-10 | Grayscale scan | Correct count of 3 throughout, instance scores 0.091–0.101. | Measure identity and geometry alongside count. | CPU |  | [`e5f9f0a`][ce5f9f0a] · [07][n07] |
| CPU-11 | Filled curve and textured background | First window precision 0.101, recall 0.724. | Keep as a background rejection test. | CPU |  | [`e5f9f0a`][ce5f9f0a] · [07][n07] |
| GPU-01 | Repeat the one-window check on Kaggle | Update 500 reached 0.9859 instance, 0.9877 combined Dice. | Keep as a GPU pipeline check. | GPU |  | [`c760acf`][cc760acf] · [GPU-01][nGPU-01] |
| GPU-50 | Train on 37 zones, validate on 19 zones and 76 sampled windows | Best update 1,800 reached 0.5703 instance, 0.7191 combined Dice. | Keep as a pilot. Broaden training coverage. | GPU | 1 h 30 min 51.9 s | [`539380c`][c539380c] · [GPU-50][nGPU-50] |
| GPU-FULL | Train from scratch on 250 zones, validate on 81 zones and 347 windows | Best update 5,700 reached 0.6503 instance, 0.7302 combined Dice. | Adopt this checkpoint for candidate generation. | GPU (Tesla T4) | 6 h 18 min 56.8 s | [`484b3bb`][c484b3bb] · [GPU-FULL][nGPU-FULL] |

CPU-06 through CPU-11 tested the single-window model. Their failure modes motivated broader training. GPU-FULL used 331 of 336 reviewed zones after excluding five style 4b zones. All three style 15 zones went into training. Sampling mixed 60% natural windows, 25% weighted by square-root style frequency and 15% dense windows. The run did not isolate the effect of this sampling policy.

## 2. Tracks, reconstruction and candidate selection

| Label | Experiment | Result | Decision and reason | Device | Runtime | GitHub commit · Notebook |
|---|---|---|---|---|---|---|
| Track coverage | Compare primary crops with all proposed crops on 188 wells and 7,391 windows | Mean geometric coverage rose from 98.09% to 99.83%. Fully uncovered wells fell from 2 to 0. | Adopt primary tracks with secondary fallback. The combined diagnostic tested all proposals, so its coverage is separate from the deployed fallback policy. | CPU | 52 min 10.4 s (detection only) | [`242df99`][c242df99] · [10][n10], [11][n11] |
| TD-2A | Original detected tracks with CB-1 | 0.274194 on three difficult wells, 0.751760 on all 32. | Adopt original tracks as the control. | CPU |  | [`5846e61`][c5846e61] · [18][n18] |
| TD-2B | Replace tracks at least 300 px wide with two overlapping crops | Pilot 0.331008, full validation 0.696747. | Drop blanket subdivision. The pilot gain reversed on the full split. | GPU + CPU |  | [`5846e61`][c5846e61] · [18][n18] |
| TD-2C | Combine original and subdivided candidates | Pilot 0.340216, full validation 0.652632. | Drop blanket combination. Revisit selective subdivision only. | GPU + CPU |  | [`5846e61`][c5846e61] · [18][n18] |
| Keep all | Retain all deduplicated candidates | 0.537214 | Keep as the unfiltered baseline. This includes reconstruction and deduplication. | CPU |  | [`5561212`][c5561212] · [16][n16] |
| Existence only | Filter using ChartLine existence confidence alone | 0.560536 @ 0.85 | Drop as the final selector. Keep confidence as a classifier input. | CPU |  | [`5561212`][c5561212] · [16][n16] |
| Oracle | Use annotations to select among fixed deduplicated paths | 0.853516 versus 0.757038 for standard CB-20B. Gap 0.096478. | Keep as a diagnostic. It cannot recover missing paths or repair geometry. | CPU |  | [`aac8992`][caac8992] · [19][n19] |
| FC-1 | Consolidate candidate fragments after CB-14 | 0.754236 @ 0.40, identical to CB-14 with zero joins across all five thresholds. | Revisit. No fragments met the joining criteria. | CPU |  | [`2f12d99`][c2f12d99] · [21][n21] |
| RC-1 | Interpolate short internal gaps with compatible endpoint slopes | CB-20B 0.757038 → 0.757100. Oracle 0.853516 → 0.853608. | Drop. Both gains were below 0.0001. | CPU |  | [`9cd9cd8`][c9cd9cd8] · [30][n30] |

## 3. CatBoost and adjacent-window selection

All models used batch 2. Training sampled windows and weighted each eligible candidate by the inverse square root of its well's eligible candidate count. The reduced set contains 67 inputs including reconstruction branch and detector confidence. The full set adds 128 query and 32 pooled features.

| Label | Experiment | Validation Curve-PQ @ threshold | Decision and reason | Device | Runtime | GitHub commit · Notebook |
|---|---|---:|---|---|---|---|
| CB-1 | Binary classifier with all 227 inputs | 0.751760 @ 0.40 | Keep as the full-feature baseline. | CPU | 12.45 s (fit) | [`5561212`][c5561212] · [16][n16] |
| CB-2 | Binary classifier with 67 inputs | 0.751110 @ 0.30 | Adopt. Close to CB-1 with 160 fewer inputs. | CPU | 7.50 s (fit) | [`5561212`][c5561212] · [16][n16] |
| CB-6 | Sweep thresholds for CB-1 and CB-2 | Best cutoffs 0.40 and 0.30 respectively | Adopt validation-based selection. Recheck after smoothing. | CPU |  | [`5561212`][c5561212] · [16][n16] |
| CB-7 | Average CB-1 and CB-2 probabilities | 0.752171 @ 0.35 | Drop as a standalone blend. Gain over CB-1 was 0.000411. | CPU |  | [`c85f130`][cc85f130] · [17][n17] |
| CB-8 | Reduce tree depth to 4 and limit training to 250 iterations | 0.745035 @ 0.35 | Drop. Lower than CB-1. | CPU |  | [`c85f130`][cc85f130] · [17][n17] |
| CB-13 | Smooth CB-1 scores across linked windows | 0.754688 @ 0.40 | Keep the smoothing method. Gain over CB-1 was 0.002928. | CPU |  | [`c85f130`][cc85f130] · [17][n17] |
| CB-14 | Apply standard smoothing to CB-7 | 0.754236 @ 0.40 | Drop. Slightly below the simpler CB-13. | CPU |  | [`2f12d99`][c2f12d99] · [21][n21] |
| CB-16 | Adjust CB-7 from recurring curve appearances in other windows | 0.753521 @ 0.35 | Drop. Below CB-14. | CPU |  | [`2f12d99`][c2f12d99] · [21][n21] |
| CB-17 | Add 17 track-context features to CB-1 | 0.753120 @ 0.35 raw, 0.751758 @ 0.45 smoothed | Revisit with complete training tracks. Sampled windows limit context. | CPU |  | [`0c82ff5`][c0c82ff5] · [22][n22] |
| CB-18 | Regress assigned curve F-score using all 227 inputs | 0.753324 raw, 0.753293 smoothed, both @ 0.35 | Keep for blending. Raw holdout 0.722702. | CPU |  | [`564e7d6`][c564e7d6] · [23][n23] |
| **CB-19** | **Apply standard smoothing to CB-2** | **0.752193 @ 0.35** | **Adopt.** At the same cutoff, raw CB-2 scored 0.750399. Best private result. | CPU |  | [`e82f801`][ce82f801] · [24a][n24a] |
| CB-25 | Regress assigned F-score using 67 inputs | 0.747360 raw, 0.752274 smoothed, both @ 0.30 | Drop as a standalone model. No clear gain over CB-19. | CPU |  | [`5981025`][c5981025] · [28][n28] |

Standard smoothing links unambiguous candidates across adjacent windows in the same track. For chains of at least three, each score receives equal weight with the chain median. CB-19 is the name for CB-2 plus this operation. The competition branch uses 0.35, matching the validation and holdout setting. The original research notebook 24 defaults to 0.30. Check the archived submission audit for an exact historical replay.

## 4. Ensembles and adaptive smoothing

Notebook 25 averaged component scores equally before smoothing. Regression scores were clipped to [0, 1]. Notebook 26 evaluated the shortlisted configurations on holdout. Notebook 27 generated the two ensemble submissions.

| Label | Components and treatment | Validation @ threshold | Holdout | Decision | Device | Runtime | GitHub commit · Notebook |
|---|---|---:|---:|---|---|---|---|
| CB-20A | CB-1 + CB-18, standard smoothing | 0.754672 @ 0.40 | — | Drop. Essentially tied with CB-13. | CPU |  | [`60d16f5`][c60d16f5] · [25][n25] |
| CB-20B | CB-2 + CB-18, standard smoothing | 0.757038 @ 0.35 | 0.727045 | Keep as the PP-2 and RC-1 control. | CPU |  | [`60d16f5`][c60d16f5] · [25][n25] |
| CB-20C | CB-1 + CB-2 + CB-18, standard smoothing | 0.755866 @ 0.40 | 0.729714 | Submitted after leading holdout. Lower private result than CB-19. | CPU |  | [`60d16f5`][c60d16f5] · [25][n25] |
| CB-20D | Same three models without smoothing | 0.754232 @ 0.40 | — | Drop. CB-20C gained 0.001635. | CPU |  | [`60d16f5`][c60d16f5] · [25][n25] |
| CB-25 + CB-1 | Reduced regressor and full classifier, smoothed | 0.751786 @ 0.35 | — | Drop. Below CB-13. | CPU |  | [`5981025`][c5981025] · [28][n28] |
| CB-25 + CB-18 | Both regressors, smoothed | 0.755135 @ 0.35 | 0.726113 | Drop. Below standard CB-20B on both splits. | CPU |  | [`5981025`][c5981025] · [28][n28] |

Notebook 29 varied the weight given to the chain median. Thresholds stayed fixed at 0.40 for CB-13 and 0.35 for CB-20B. Wins, losses and ties compare CB-20B variants with standard CB-20B on the same 32 validation wells.

| Label | Median weighting rule | CB-13 | CB-20B | Wins / losses / ties | Decision | Device | Runtime | GitHub commit · Notebook |
|---|---|---:|---:|---:|---|---|---|---|
| Standard | Fixed 50% | 0.754688 | 0.757038 | — | Keep as control. | CPU |  | [`03755de`][c03755de] · [29][n29] |
| PP-2A | Leave very low and very high scores unchanged | 0.755221 | 0.757513 | 2 / 1 / 29 | Drop. Limited effect. | CPU |  | [`03755de`][c03755de] · [29][n29] |
| PP-2B | Reduce weight as adjacent match cost increases | 0.755003 | 0.757702 | 7 / 3 / 22 | Drop in favor of PP-2C. | CPU |  | [`03755de`][c03755de] · [29][n29] |
| **PP-2C** | Reduce weight as scores within a chain disagree | **0.755605** | **0.758122** | **6 / 1 / 25** | Keep for Hybrid-AS. Holdout improved on 10 wells with 20 ties and no losses. | CPU |  | [`03755de`][c03755de] · [29][n29] |

[c31e2bb6]: https://github.com/shchipts/working_env/commit/31e2bb67e632c4691393debedefdec491da02598
[n26]: https://github.com/shchipts/working_env/blob/31e2bb67e632c4691393debedefdec491da02598/notebooks/26_colab_holdout.ipynb
[ce82f801]: https://github.com/shchipts/working_env/commit/e82f8018a5a1eb89aeeb922377747eb0421623b9
[n24]: https://github.com/shchipts/working_env/blob/e82f8018a5a1eb89aeeb922377747eb0421623b9/notebooks/24_kaggle_cb19.ipynb
[c0ab2d47]: https://github.com/shchipts/working_env/commit/0ab2d471fa81195c2dbf14a47f728f004ba07c72
[n27]: https://github.com/shchipts/working_env/blob/0ab2d471fa81195c2dbf14a47f728f004ba07c72/notebooks/27_kaggle_ensembles.ipynb
[cd031be3]: https://github.com/shchipts/working_env/commit/d031be32954edff8553a68cb7a774a68c6819bb0
[n20]: https://github.com/shchipts/working_env/blob/d031be32954edff8553a68cb7a774a68c6819bb0/notebooks/20_kaggle_cb13.ipynb
[c0387101]: https://github.com/shchipts/working_env/commit/0387101d0230fd76c52c2bd480498f8b2931e739
[n03]: https://github.com/shchipts/working_env/blob/0387101d0230fd76c52c2bd480498f8b2931e739/notebooks/03_train.ipynb
[n04]: https://github.com/shchipts/working_env/blob/0387101d0230fd76c52c2bd480498f8b2931e739/notebooks/04_validation.ipynb
[ce5f9f0a]: https://github.com/shchipts/working_env/commit/e5f9f0aed361e92f9cdb07a57b935bf04c4915ad
[n07]: https://github.com/shchipts/working_env/blob/e5f9f0aed361e92f9cdb07a57b935bf04c4915ad/notebooks/07_experiment_results.ipynb
[cc760acf]: https://github.com/shchipts/working_env/commit/c760acf52debc2f1dcf01cb9bf57f250dd427d5c
[nGPU-01]: https://github.com/shchipts/working_env/blob/c760acf52debc2f1dcf01cb9bf57f250dd427d5c/notebooks/GPU-01.ipynb
[c539380c]: https://github.com/shchipts/working_env/commit/539380c2ffc0ef46d27189b86e9dc3763d837eff
[nGPU-50]: https://github.com/shchipts/working_env/blob/539380c2ffc0ef46d27189b86e9dc3763d837eff/notebooks/GPU-50.ipynb
[c484b3bb]: https://github.com/shchipts/working_env/commit/484b3bb681501a39b9c0c0abff957663ce9e6088
[nGPU-FULL]: https://github.com/shchipts/working_env/blob/484b3bb681501a39b9c0c0abff957663ce9e6088/notebooks/GPU-FULL.ipynb
[c242df99]: https://github.com/shchipts/working_env/commit/242df995c9e851e801ad31f01e9bfdc1c88f8e3f
[n10]: https://github.com/shchipts/working_env/blob/242df995c9e851e801ad31f01e9bfdc1c88f8e3f/notebooks/10_track_detection.ipynb
[n11]: https://github.com/shchipts/working_env/blob/242df995c9e851e801ad31f01e9bfdc1c88f8e3f/notebooks/11_track_evaluation.ipynb
[c5846e61]: https://github.com/shchipts/working_env/commit/5846e6180311a4ff8e79dd4ef711598455087ec0
[n18]: https://github.com/shchipts/working_env/blob/5846e6180311a4ff8e79dd4ef711598455087ec0/notebooks/18_track_subdivision.ipynb
[c5561212]: https://github.com/shchipts/working_env/commit/556121285642efe35304877bf38288ec177fdc2b
[n16]: https://github.com/shchipts/working_env/blob/556121285642efe35304877bf38288ec177fdc2b/notebooks/16_catboost.ipynb
[caac8992]: https://github.com/shchipts/working_env/commit/aac8992978cb539f5735de3a28633fef3a7b3c5e
[n19]: https://github.com/shchipts/working_env/blob/aac8992978cb539f5735de3a28633fef3a7b3c5e/notebooks/19_oracle_classifier.ipynb
[c2f12d99]: https://github.com/shchipts/working_env/commit/2f12d997900ed945cc7e15dbc100a74649ce4bc4
[n21]: https://github.com/shchipts/working_env/blob/2f12d997900ed945cc7e15dbc100a74649ce4bc4/notebooks/21_postprocessing_experiments.ipynb
[c9cd9cd8]: https://github.com/shchipts/working_env/commit/9cd9cd80944768b4ded1bf70bd9600ae3a80ef5e
[n30]: https://github.com/shchipts/working_env/blob/9cd9cd80944768b4ded1bf70bd9600ae3a80ef5e/notebooks/30_colab_rc1.ipynb
[cc85f130]: https://github.com/shchipts/working_env/commit/c85f1306382ff61f1aadb38762d7cbacdc5b032e
[n17]: https://github.com/shchipts/working_env/blob/c85f1306382ff61f1aadb38762d7cbacdc5b032e/notebooks/17_classifier_experiments.ipynb
[c0c82ff5]: https://github.com/shchipts/working_env/commit/0c82ff57dc258c70ed4129fea678b9fb4afdd27b
[n22]: https://github.com/shchipts/working_env/blob/0c82ff57dc258c70ed4129fea678b9fb4afdd27b/notebooks/22_cb17_track_context.ipynb
[c564e7d6]: https://github.com/shchipts/working_env/commit/564e7d694530c5f13a29a02cb5165f2e36620800
[n23]: https://github.com/shchipts/working_env/blob/564e7d694530c5f13a29a02cb5165f2e36620800/notebooks/23_colab_cb18.ipynb
[n24a]: https://github.com/shchipts/working_env/blob/e82f8018a5a1eb89aeeb922377747eb0421623b9/notebooks/24a_local_cb19_validation.ipynb
[c5981025]: https://github.com/shchipts/working_env/commit/5981025c47a81beb9341e6e3fa7ef86abc880670
[n28]: https://github.com/shchipts/working_env/blob/5981025c47a81beb9341e6e3fa7ef86abc880670/notebooks/28_colab_cb25.ipynb
[c60d16f5]: https://github.com/shchipts/working_env/commit/60d16f500f0c566ef2c170f7bef225f8ac011976
[n25]: https://github.com/shchipts/working_env/blob/60d16f500f0c566ef2c170f7bef225f8ac011976/notebooks/25_colab_cb20.ipynb
[c03755de]: https://github.com/shchipts/working_env/commit/03755dec0e6d459f86234e4742518e64df8ffd83
[n29]: https://github.com/shchipts/working_env/blob/03755dec0e6d459f86234e4742518e64df8ffd83/notebooks/29_local_pp2.ipynb
