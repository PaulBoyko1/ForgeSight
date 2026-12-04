import pandas as pd

from forgesight.data.audit import summarize_manifest


def test_audit_counts_split_labels_domains_and_missing_masks() -> None:
    manifest = pd.DataFrame(
        [
            ("train", "regular", 0, None),
            ("test_public", "regular", 0, None),
            ("test_public", "regular", 1, "mask.png"),
            ("test_public", "shift_1", 1, None),
        ],
        columns=["split", "domain", "label", "mask_path"],
    )
    assert summarize_manifest(manifest) == {
        "images": 4,
        "splits": {
            "train": {
                "images": 1, "normal": 1, "anomalous": 0, "missing_anomalous_masks": 0,
                "domains": {
                    "regular": {
                        "images": 1, "normal": 1, "anomalous": 0, "missing_anomalous_masks": 0,
                    },
                },
            },
            "test_public": {
                "images": 3, "normal": 1, "anomalous": 2, "missing_anomalous_masks": 1,
                "domains": {
                    "regular": {
                        "images": 2, "normal": 1, "anomalous": 1, "missing_anomalous_masks": 0,
                    },
                    "shift_1": {
                        "images": 1, "normal": 0, "anomalous": 1, "missing_anomalous_masks": 1,
                    },
                },
            },
        },
    }
