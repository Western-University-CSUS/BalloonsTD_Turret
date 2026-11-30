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