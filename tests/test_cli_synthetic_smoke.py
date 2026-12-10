"""Offline CLI smoke test using generated images, not benchmark data."""

import csv
import json
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

from forgesight import cli


def test_synthetic_category_fit_checkpoint_evaluate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    category = tmp_path / "synthetic"
    examples = [
        ("train/good/000_regular.png", "RGB", 20),
        ("validation/good/000_regular.png", "RGB", 25),
        ("test_public/good/000_regular.png", "RGB", 20),
        ("test_public/bad/000_regular.png", "RGB", 230),
        ("test_public/bad/000_shift_1.png", "RGB", 180),
        ("test_public/ground_truth/bad/000_regular_mask.png", "L", 255),
        ("test_public/ground_truth/bad/000_shift_1_mask.png", "L", 255),
    ]
    for relative, mode, value in examples:
        target = category / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        color = (value, value, value) if mode == "RGB" else value
        Image.new(mode, (32, 32), color).save(target)

    def invoke(command: str, *flags: str) -> str:
        monkeypatch.setattr(sys, "argv", ["forgesight", command, str(category), *flags])
        cli.main()
        return capsys.readouterr().out

    audit = json.loads(invoke("audit"))["splits"]
    assert audit["train"]["images"] == 1
    assert audit["validation"]["images"] == 1
    assert audit["test_public"]["images"] == 3
    assert audit["test_public"]["missing_anomalous_masks"] == 0

    checkpoint = tmp_path / "artifacts" / "smoke.pt"
    common = ("--checkpoint", str(checkpoint), "--image-size", "32", "--batch-size", "2")
    scores = tmp_path / "exports" / "scores.csv"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        assert "validation threshold:" in invoke("fit", *common, "--untrained-backbone")
        report = json.loads(invoke("evaluate", *common, "--reference-domain", "regular"))
        image_only = json.loads(
            invoke(
                "evaluate", *common, "--image-only", "--scores-csv", str(scores),
                "--time-inference",
            )
        )

    assert image_only["image"] == report["image"]
    assert "inference_timing" not in report
    timing = image_only["inference_timing"]
    assert timing["scope"] == "cpu_model_predict_only"
    assert timing["warmup_batches"] == 0
    assert timing["batches"] == 2
    assert timing["images"] == 3
    assert timing["total_seconds"] > 0
    assert timing["images_per_second"] == pytest.approx(3 / timing["total_seconds"])
    assert image_only["pixel_auroc_status"] == "disabled_by_request"
    assert "pixel_auroc" not in image_only
    with scores.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["image_path"] for row in rows] == [
        "test_public/bad/000_regular.png",
        "test_public/bad/000_shift_1.png",
        "test_public/good/000_regular.png",
    ]
    assert [int(row["label"]) for row in rows] == [1, 1, 0]
    cutoff = image_only["operating_point"]["threshold"]
    for row in rows:
        predicted = float(row["anomaly_score"]) > cutoff
        assert row["predicted_anomaly"] == str(predicted)
    assert checkpoint.is_file()
    assert report["configuration"]["category"] == "synthetic"
    assert report["configuration"]["backbone_initialization"] == "random"
    assert report["inputs"]["images"] == 3
    assert 0 <= report["image"]["auroc"] <= 1
    assert report["pixel_auroc_status"] == "computed"
    assert 0 <= report["pixel_auroc"] <= 1
    assert report["operating_point"]["threshold"] >= 0
    assert report["reference_domain"] == "regular"
    assert report["domains"][0]["auroc_degradation"] == 0
    assert report["domain_metric_omissions"] == [
        {"domain": "shift_1", "normal": 0, "anomalous": 1, "reason": "single_image_class"},
    ]
