import json

import prepare_public_data
import pytest
from prepare_public_data import apply_open_images_corrections, prepare_kaggle


def write_kaggle_image(root, stem, label):
    (root / "train" / "images" / f"{stem}.jpg").write_bytes(b"jpg")
    (root / "train" / "labels" / f"{stem}.txt").write_text(label)


def test_prepare_kaggle_keeps_one_copy_per_original_and_sets_class_zero(tmp_path):
    source = tmp_path / "kaggle"
    (source / "train" / "images").mkdir(parents=True)
    (source / "train" / "labels").mkdir(parents=True)
    write_kaggle_image(source, "a_jpg.rf.111", "3 0.5 0.5 0.1 0.1\n")
    write_kaggle_image(source, "a_jpg.rf.222", "3 0.5 0.5 0.1 0.1\n")
    write_kaggle_image(source, "b_jpg.rf.333", "2 0.2 0.2 0.1 0.1\n\n")

    prepare_kaggle(source, tmp_path / "out")

    images = sorted(p.name for p in (tmp_path / "out" / "images").iterdir())
    assert images == ["a_jpg.rf.111.jpg", "b_jpg.rf.333.jpg"]
    label = (tmp_path / "out" / "labels" / "b_jpg.rf.333.txt").read_text()
    assert label == "0 0.2 0.2 0.1 0.1\n"


def use_corrections(tmp_path, monkeypatch, corrections):
    path = tmp_path / "corrections.json"
    path.write_text(json.dumps(corrections))
    monkeypatch.setattr(prepare_public_data, "OPEN_IMAGES_CORRECTIONS", path)


def test_corrections_replace_bunch_box_and_keep_other_rows(tmp_path, monkeypatch):
    labels = tmp_path / "labels" / "train"
    labels.mkdir(parents=True)
    # Export writes 6 decimals; corrections match by value, not text.
    (labels / "img.txt").write_text("0 0.500000 0.500000 0.900000 0.900000\n0 0.1 0.1 0.1 0.1\n")
    use_corrections(tmp_path, monkeypatch, {"train": {"img": {
        "remove": ["0 0.5 0.5 0.9 0.9"],
        "add": ["0 0.3 0.3 0.2 0.2", "0 0.7 0.7 0.2 0.2"],
    }}})

    apply_open_images_corrections(tmp_path)

    assert (labels / "img.txt").read_text().splitlines() == [
        "0 0.1 0.1 0.1 0.1", "0 0.3 0.3 0.2 0.2", "0 0.7 0.7 0.2 0.2",
    ]


def test_corrections_fail_when_bunch_box_is_missing(tmp_path, monkeypatch):
    labels = tmp_path / "labels" / "train"
    labels.mkdir(parents=True)
    (labels / "img.txt").write_text("0 0.1 0.1 0.1 0.1\n")
    use_corrections(tmp_path, monkeypatch, {"train": {"img": {
        "remove": ["0 0.5 0.5 0.9 0.9"], "add": [],
    }}})

    with pytest.raises(ValueError, match="missing"):
        apply_open_images_corrections(tmp_path)
