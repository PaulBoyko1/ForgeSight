import json
import sys
from pathlib import Path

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
