# Local inputs

Keep competition files here on an authorized machine. Git ignores everything in
this directory except this guide. A separate cloud checkout needs its own copy.

- selected_zones.csv with columns `image_id,zone_id`. Preserve leading zeros in
  image IDs and use zero-based indices into the original zone list.
- train_manifest.csv and corresponding train_curves_bXX.csv rows
- Matching TIFF and reference PNG in train_images_bXX/ and train_masks_bXX/
- metric.py and metric_native.rs for checking official scoring behavior

For CPU debugging, one image and its matching records are enough.
