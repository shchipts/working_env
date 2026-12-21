# ROGII Wellbore Curve Recognition

This repository contains solution to the ROGII Wellbore Curve Tracing competition on Kaggle. It achieved a **Curve-PQ score of 0.7267 on the private leaderboard**.

The [Kaggle competition](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing/overview) challenged participants to turn scanned well logs into digital curves. Each scan can contain several charts where measurement curves cross, overlap or disappear behind grid lines and text. The task was to trace each target curve as a sequence of points in the original image, preserving gaps and keeping individual curves separate.

## From scan to submission

Our pipeline separates tracing from selection. ChartLine finds visible curves on a well log, and CatBoost classifier estimates which of those curves are annotated on a track.

```mermaid
flowchart TD
    A["1 · Track detection<br/>Locate chart tracks from the printed grid<br/>and divide them into 1,600-row windows"]
    T["ChartLine training<br/>Train on 250 zones<br/>where every visible curve is annotated"]
    B["2 · ChartLine inference<br/>Predict individual curve masks<br/>in each track window"]
    C["3 · Candidate reconstruction<br/>Trace masks into polylines, measure stroke<br/>appearance and remove duplicate candidates"]
    D["4 · CatBoost classification<br/>Score each candidate using 67 features<br/>from the curve, its neighbors and the scan"]
    E["5 · Smoothing and export<br/>Smooth scores across adjacent windows<br/>and export curves scoring 0.35 or higher"]
    A --> B --> C --> D --> E
    T -. Trained model .-> B
    classDef detect fill:#e8f1ff,stroke:#3166a6,color:#15375d
    classDef trace fill:#e1f5ef,stroke:#187563,color:#12493e
    classDef select fill:#fff2d6,stroke:#b37b1b,color:#65420c
    class A,T detect
    class B,C trace
    class D,E select
```

*Figure 1. ChartLine-CatBoost solution pipeline. Step 2 adapts [ChartLine (DOI 10.3390/s24217015)](https://doi.org/10.3390/s24217015) for scanned well logs.*

## Further reading

- [DESIGN.md](DESIGN.md) explains the technical decisions, feature groups and evaluation method.
- [REPRODUCTION_FLOW.md](REPRODUCTION_FLOW.md) describes how to generate a submission with pretrained models or train both models from the original competition data.

## Performance

**Curve-PQ scores** on the validation split of the competition training data and on the private leaderboard. Higher is better.

| Evaluation | ChartLine candidates | CatBoost classifier with smoothing | Oracle |
|---|---:|---:|---:|
| Batch 2 validation (32 wells) | 0.5372 | 0.7522 | 0.8535 |
| Private leaderboard | | **0.7267** | |

The validation comparison uses the same reconstructed, deduplicated curves in all three columns. The **ChartLine baseline** keeps every candidate. The **classifier** uses CatBoost and adjacent-window smoothing to retain candidates scoring at least 0.35. The **oracle** uses ground-truth annotations to select the best subset of available curves without changing their geometry.
