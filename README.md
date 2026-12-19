# Wellbore ChartLine

Project skeleton for [ChartLine](https://doi.org/10.3390/s24217015) with individual curve masks.
The notebooks load settings. Model, data and training modules are placeholders.

## Windows setup

From the checkout in PowerShell with Python 3.11 or 3.12 installed, run

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

See [local inputs](data/README.md) for the sample layout. Keep restricted data
out of commits. Save local run artifacts in outputs/.

Open notebooks 02 through 05 for preprocessing, training, validation and
prediction. Each reads configs/cpu_debug.yaml over default.yaml. To inspect
a GPU profile, change the filename to gpu_50_zones.yaml or gpu_full.yaml.
Paths in settings are relative to the project root. Dependencies currently
cover configuration and notebooks only.

## Planned workflow

- Split fully annotated zones by image before sampling. Preserve source pixels,
  crop exact rectangles and pad white. Cover short zones completely. For zones
  over 8,000 rows, sample five full-width windows per epoch with random offsets
  in training and fixed anchors for validation.
- Keep one instance per source curve across gaps and wraps. Verify coordinate
  jump handling against the official scorer before implementing interpolation.
- Combine multiscale ChartLine features with 20 queries, independent masks,
  existence scores and curve embeddings. Start with Hungarian matching and
  Dice plus binary cross-entropy.
- Overfit one fixed window on CPU, then expand to 50 training zones and the
  full training split on GPU. Track matched instance Dice and combined Dice
  before evaluating reconstructed polylines with Curve-PQ.
