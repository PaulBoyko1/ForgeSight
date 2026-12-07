import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from forgesight import cli


def test_audit_cli_does_not_load_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = pd.DataFrame(
        [("test_public", "shift_1", 1, None)],
        columns=["split", "domain", "label", "mask_path"],
    )
    monkeypatch.setattr(sys, "argv", ["forgesight", "audit", "can"])
    monkeypatch.setattr(
        cli, "discover_category", lambda path: manifest if path == Path("can") else None,
    )

    def fail_load(path: Path) -> None:
        raise AssertionError(f"audit unexpectedly loaded {path}")

    monkeypatch.setattr(cli.PatchMemory, "load", fail_load)
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["splits"]["test_public"]["domains"]["shift_1"]["missing_anomalous_masks"] == 1


def test_benchmark_reports_model_only_scope(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    sample = SimpleNamespace(shape=(2, 3, 64, 64))
    sentinel = object()
    monkeypatch.setattr(
        sys, "argv",
        [
            "forgesight", "benchmark", "--checkpoint", "can.pt",
            "--image-size", "64", "--batch-size", "2",
        ],
    )
    monkeypatch.setattr(
        cli.PatchMemory, "load", lambda path: sentinel if path == Path("can.pt") else None,
    )
    monkeypatch.setattr(
        cli.torch, "zeros", lambda *shape: sample if shape == sample.shape else None,
    )

    def measure(model: object, inputs: object) -> dict[str, float]:
        assert model is sentinel
        assert inputs is sample
        return {"latency_median_ms": 2.0}

    monkeypatch.setattr(cli, "benchmark_inference", measure)
    cli.main()
    assert json.loads(capsys.readouterr().out) == {
        "scope": "model_inference_only",
        "input": "synthetic_zeros",
        "input_shape": [2, 3, 64, 64],
        "latency_median_ms": 2.0,
    }


def test_evaluate_parser_accepts_opt_in_reference_domain() -> None:
    args = cli.build_parser().parse_args(
        ["evaluate", "can", "--checkpoint", "can.pt", "--reference-domain", "regular"]
    )
    assert args.reference_domain == "regular"
    defaults = cli.build_parser().parse_args(["evaluate", "can", "--checkpoint", "can.pt"])
    assert defaults.reference_domain is None


def test_evaluation_metadata_records_checkpoint_content(tmp_path: Path) -> None:
    checkpoint = tmp_path / "can.pt"
    content = b"synthetic checkpoint bytes"
    checkpoint.write_bytes(content)
    args = cli.build_parser().parse_args(
        ["evaluate", "dataset/can", "--checkpoint", str(checkpoint), "--image-size", "64"]
    )
    result = cli._evaluation_metadata(args)
    assert result == {
        "category": "can",
        "checkpoint_sha256": hashlib.sha256(content).hexdigest(),
        "image_size": 64,
        "batch_size": 8,
    }
    checkpoint.write_bytes(b"another checkpoint saved under the same name")
    assert cli._evaluation_metadata(args)["checkpoint_sha256"] != result["checkpoint_sha256"]


def test_fit_parser_keeps_pretraining_unless_offline_override_is_set() -> None:
    parser = cli.build_parser()
    common = ["fit", "synthetic", "--checkpoint", "smoke.pt"]
    assert parser.parse_args(common).untrained_backbone is False
    assert parser.parse_args([*common, "--untrained-backbone"]).untrained_backbone is True
