# Local inputs

Git tracks this guide and three experiment inputs. Other local files are ignored.

- `selected_zones.csv` contains 336 manual selections for GPU-FULL.
- `zones.csv` contains the corresponding notebook 08 statistics.
- `b02_classifier_split.csv` assigns 250 training, 32 validation and 30 holdout wells.

Retraining the historical GPU-50 pilot requires a separate private `selected_zones_gpu50.csv` (37 train and 19 validation zones). Notebook 09 reads the plan from its checkpoint.

 Keep competition data on an authorized machine.

For the default Windows CPU run place these extracted files directly in this folder.

- `2b4bdd31.tif` RGB, RGBA or grayscale scan
- `2b4bdd31.png` optional reference mask for notebook 02 only
- `train_curves.csv` with columns `id,curves,zone`. Keep the original JSON lists and CSV quoting. Rectangles use source pixels [left, top, right, bottom] with exclusive right and bottom.

The tracked selection already includes `2b4bdd31`, zone 2. Zone indices are zero-based. Read image IDs as strings to preserve leading zeros.
