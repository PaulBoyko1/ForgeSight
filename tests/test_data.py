from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from forgesight.data.mvtec import ManifestDataset, discover_category


def _image(path: Path, value: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((16, 16, 3), value, dtype=np.uint8)).save(path)


def test_discover_category_and_dataset(tmp_path: Path) -> None:
    root = tmp_path / "can"
    _image(root / "train" / "good" / "000.png")
    _image(root / "validation" / "good" / "001.png")
    _image(root / "test_public" / "good" / "002.png")
    _image(root / "test_public" / "dent" / "003.png")
    _image(root / "ground_truth" / "dent" / "003_mask.png", value=255)

    manifest = discover_category(root)
    assert len(manifest) == 4
    anomaly = manifest[manifest["label"] == 1].iloc[0]
    assert anomaly["defect_type"] == "dent"
    assert anomaly["mask_path"].endswith("003_mask.png")

    dataset = ManifestDataset(manifest[manifest["label"] == 1], image_size=32)
    image, label, mask, domain = dataset[0]
    assert image.shape == (3, 32, 32)
    assert label == 1
    assert mask.sum() == 32 * 32
    assert domain == "default"


def test_discover_rejects_anomalous_training_images(tmp_path: Path) -> None:
    root = tmp_path / "can"
    _image(root / "train" / "dent" / "000.png")

    with pytest.raises(ValueError, match="normal images only"):
        discover_category(root)


def test_discover_ad2_uses_public_masks_only_as_annotations(tmp_path: Path) -> None:
    root = tmp_path / "can"
    good = root / "test_public" / "good" / "000_regular.png"
    bad = root / "test_public" / "bad" / "000_shift_1.png"
    mask = root / "test_public" / "ground_truth" / "bad" / "000_shift_1_mask.png"
    for path in (
        good,
        bad,
        mask,
        root / "test_public" / "ground_truth" / "bad" / "orphan_mask.png",
        root / "test_private" / "000.png",
        root / "test_private_mixed" / "000.png",
        root / "ground_truth" / "bad" / mask.name,
    ):
        _image(path)

    manifest = discover_category(root).set_index("image_path")
    assert set(manifest.index) == {str(good), str(bad)}
    assert manifest.loc[str(good), ["split", "label"]].tolist() == ["test_public", 0]
    assert pd.isna(manifest.loc[str(good), "mask_path"])
    assert manifest.loc[str(bad), ["split", "label", "mask_path"]].tolist() == [
        "test_public", 1, str(mask),
    ]


def test_discover_preserves_classic_root_level_masks(tmp_path: Path) -> None:
    root = tmp_path / "can"
    bad = root / "test" / "dent" / "001.png"
    mask = root / "ground_truth" / "dent" / "001_mask.png"
    _image(bad)
    _image(mask)

    manifest = discover_category(root)
    assert manifest[["image_path", "split", "label", "mask_path"]].values.tolist() == [
        [str(bad), "test", 1, str(mask)]
    ]
