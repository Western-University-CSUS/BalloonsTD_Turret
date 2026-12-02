"""Prepare and audit the two public balloon datasets for Stage 1."""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from preview_label import IMAGE_SUFFIXES, write_previews


def prepare_kaggle(source, output):
    images = output / "images"
    labels = output / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    seen = set()
    for image in sorted((source / "train" / "images").iterdir()):
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        original = image.stem.split("_jpg.rf.", 1)[0]
        if original in seen:
            continue
        seen.add(original)
        label = source / "train" / "labels" / image.with_suffix(".txt").name
        rows = []
        for line in label.read_text().splitlines():
            if line.strip():
                _, *box = line.split()
                rows.append(" ".join(["0", *box]))
        (labels / label.name).write_text("".join(f"{row}\n" for row in rows))
        copyfile(image, images / image.name)


def prepare_open_images(output):
    import fiftyone as fo
    import fiftyone.zoo as foz
    from fiftyone import ViewField as F

    for split, destination in (("train", "train"), ("validation", "val")):
        dataset = foz.load_zoo_dataset(
            "open-images-v7", split=split, label_types=["detections"], classes=["Balloon"],
            only_matching=True,
        )
        detection_fields = [
            name for name, field in dataset.get_field_schema().items()
            if isinstance(field, fo.EmbeddedDocumentField) and field.document_type is fo.Detections
        ]
        if len(detection_fields) != 1:
            raise ValueError(f"Expected one detection field, found {detection_fields}")
        field = detection_fields[0]
        view = dataset.filter_labels(
            field, (F("label") == "Balloon") & (F("IsGroupOf") == False),  # noqa: E712
        )
        view.set_field(f"{field}.detections.label", "balloon").export(
            export_dir=str(output), dataset_type=fo.types.YOLOv5Dataset,
            label_field=field, split=destination, classes=["balloon"], include_path=False,
        )


def audit_split(images, labels):
    samples = []
    boxes = 0
    for image in sorted(images.iterdir()):
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = labels / image.with_suffix(".txt").name
        for line in label.read_text().splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5 or fields[0] != "0":
                raise ValueError(f"Invalid balloon annotation in {label}: {line}")
            x, y, width, height = map(float, fields[1:])
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                raise ValueError(f"Invalid YOLO coordinates in {label}: {line}")
            boxes += 1
        samples.append((image, label))
    if not samples or not boxes:
        raise ValueError(f"No labeled balloons in {images}")
    return samples, boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle-root", type=Path, default=Path("pinpoint-data"))
    parser.add_argument("--output", type=Path, default=Path("pinpoint-data/public"))
    parser.add_argument("--previews", type=Path, default=Path("pinpoint-data/t5-previews"))
    parser.add_argument("--dataset", choices=["both", "oi_balloon", "serhiibiruk"], default="both")
    args = parser.parse_args()
    datasets = ("serhiibiruk", "oi_balloon") if args.dataset == "both" else (args.dataset,)

    args.output.mkdir(parents=True, exist_ok=True)
    for name in datasets:
        destination = args.output / name
        if destination.exists():
            parser.error(f"{destination} already exists. Choose a fresh --output for a rerun.")
        with TemporaryDirectory(dir=args.output) as temporary:
            staged = Path(temporary) / name
            if name == "serhiibiruk":
                prepare_kaggle(args.kaggle_root, staged)
                splits = {"train": (staged / "images", staged / "labels")}
            else:
                prepare_open_images(staged)
                splits = {
                    split: (staged / "images" / split, staged / "labels" / split)
                    for split in ("train", "val")
                }
            all_samples = []
            for split, (images, labels) in splits.items():
                samples, boxes = audit_split(images, labels)
                all_samples.extend(samples)
                print(f"{name} {split}: {len(samples)} images, {boxes} boxes", flush=True)
            write_previews(all_samples, args.previews / name)
            staged.rename(destination)


if __name__ == "__main__":
    main()
