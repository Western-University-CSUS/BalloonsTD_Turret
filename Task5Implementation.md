From the Phase 1 ROADMAP. Terms in bold capitals are defined in GLOSSARY.md.

Owner: @asanghv2. Depends on: nothing. Blocks: T6.

Why. Stage 1 trains only on public data to prove the training pipeline. Details: datasets-and-split.md §1.

Steps.

Open Images V7 Balloon via FiftyOne (pip install fiftyone). Export the train split, and the validation split separately (it becomes Stage 1 val). Drop group-of boxes (one box around a whole bunch). Don't use the Ultralytics open-images-v7.yaml auto-download: it pulls about 561 GB.
serhiibiruk (Kaggle serhiibiruk/balloon-object-detection), already YOLO format. Use train/ only, never its valid/ (it leaks into train). De-duplicate Roboflow copies by the filename stem before _jpg.rf.: keep one file per stem. Expect roughly 500 originals.
Make every label class id 0 (balloon).
Upload to the Drive layout above. Put the conversion code in scripts/prepare_public_data.py so it can be re-run.
Starter code (from the research; check the label field name with ds.get_field_schema()):

import fiftyone as fo
import fiftyone.zoo as foz
from fiftyone import ViewField as F

for split, out_split in (("train", "train"), ("validation", "val")):
    ds = foz.load_zoo_dataset("open-images-v7", split=split,
                              label_types=["detections"], classes=["Balloon"])
    view = ds.filter_labels("ground_truth",
                            (F("label") == "Balloon") & (F("IsGroupOf") == False))  # noqa: E712
    view.export(export_dir="oi_balloon", dataset_type=fo.types.YOLOv5Dataset,
                label_field="ground_truth", split=out_split, classes=["Balloon"])
Done when: both sets are in the Drive; the issue lists image and box counts per set (Open Images train should be about 2.3k images after dropping group-of boxes); 20 random images per set checked by eye with their boxes drawn.

## Reproduce the export

From the repo root, use Python 3.11. Extract the Kaggle archive so
`pinpoint-data/train/` contains `images/` and `labels/`. Then run:

```sh
python -m pip install -e ".[dev]" fiftyone
python scripts/prepare_public_data.py
```

The script prints image and box counts for each split and writes 20
seeded random previews per dataset to `pinpoint-data/t5-previews/`.
It keeps the first Kaggle image in filename order for each original
stem and preserves the selected image's matching label file. Pass
`--dataset serhiibiruk` or `--dataset oi_balloon` to prepare one
dataset, or `--output <new-directory>` to regenerate an existing export.

The output under `pinpoint-data/public/` matches the Drive layout.
Open Images uses `images/{train,val}` and `labels/{train,val}`.
Kaggle uses `images/` and `labels/` directly under `serhiibiruk/`.

## Local verification

| Dataset | Split | Images | Boxes |
| --- | --- | ---: | ---: |
| Open Images V7 | Train | 2,273 | 11,900 |
| Open Images V7 | Validation | 38 | 120 |
| serhiibiruk | Train | 515 | 2,295 |

Reviewed 20 boxed previews from each dataset. Open Images includes source
annotations for hot-air balloons, parade inflatables and balloon sculptures.
Some Kaggle previews show balloons without annotations. The export preserves
the source annotations after the specified filtering and class normalization.
