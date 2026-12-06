import pathlib

label_dir = pathlib.Path("pinpoint-data/train/labels")
label_paths = sorted(label_dir.glob("*.txt"))

total_boxes = 0
for label_path in label_paths:
    rows = label_path.read_text().splitlines()
    boxes = [row for row in rows if row.strip()]
    total_boxes += len(boxes)

print(f"Label files: {len(label_paths)}")
print(f"Total boxes: {total_boxes}")

kept_labels = {}

for label_path in label_paths:
    source_name = label_path.stem.split("_jpg.rf.", 1)[0]
    if source_name not in kept_labels:
        kept_labels[source_name] = label_path

kept_boxes = 0
for label_path in kept_labels.values():
    for row in label_path.read_text().splitlines():
        if row.strip():
            kept_boxes += 1

print(f"Kept label files: {len(kept_labels)}")
print(f"Kept annotation rows: {kept_boxes}")