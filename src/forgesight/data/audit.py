"""Summarize manifest counts before fitting or evaluating a checkpoint."""

from __future__ import annotations

import pandas as pd


def summarize_manifest(manifest: pd.DataFrame) -> dict[str, object]:
    """Count discovered paths and mask links; this does not open image files."""
    splits: dict[str, object] = {}

    def counts(group: pd.DataFrame) -> dict[str, int]:
        anomalous = group[group["label"] == 1]
        return {
            "images": len(group),
            "normal": len(group) - len(anomalous),
            "anomalous": len(anomalous),
            "missing_anomalous_masks": int(anomalous["mask_path"].isna().sum()),
        }

    for split, group in manifest.groupby("split", sort=True):
        splits[str(split)] = {
            **counts(group),
            "domains": {
                str(domain): counts(rows)
                for domain, rows in group.groupby("domain", sort=True)
            },
        }
    return {"images": len(manifest), "splits": splits}
