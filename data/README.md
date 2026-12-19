# Local inputs

Git ignores everything here except this guide. Keep competition data on an authorized machine.

For the default Windows CPU run place these extracted files directly in this folder.

- `2b4bdd31.tif` RGB, RGBA or grayscale scan
- `2b4bdd31.png` optional reference mask for notebook 02 only
- `train_curves.csv` with columns `id,curves,zone`. Keep the original JSON lists and CSV quoting. Rectangles use source pixels [left, top, right, bottom] with exclusive right and bottom.
- `selected_zones.csv` with the following header and example row

```csv
image_id,zone_id
2b4bdd31,2
```

Preserve leading zeros. Zone 2 means the third rectangle. Multiple rows are supported.
Use the original zero-based list order for both zones and curves. No manifest is required.
