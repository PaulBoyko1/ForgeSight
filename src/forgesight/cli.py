"""ForgeSight command-line workflows."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from forgesight.data.audit import summarize_manifest
from forgesight.data.mvtec import ManifestDataset, discover_category
from forgesight.evaluation.benchmark import benchmark_inference
from forgesight.evaluation.metrics import (
    binary_anomaly_metrics,
    pixel_auroc,
    threshold_anomaly_metrics,
)
from forgesight.evaluation.shift import domain_metric_omissions, metrics_by_domain
from forgesight.models.features import ResNet18PatchExtractor
from forgesight.models.patch_memory import PatchMemory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forgesight")
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("manifest", help="discover a MVTec-style category")
    manifest.add_argument("category", type=Path)
    manifest.add_argument("--output", type=Path, required=True)

    audit = subparsers.add_parser("audit", help="report split, label, lighting, and mask counts")
    audit.add_argument("category", type=Path)

    fit = subparsers.add_parser("fit", help="fit PatchMemory on normal training images")
    fit.add_argument("category", type=Path)
    fit.add_argument("--checkpoint", type=Path, required=True)
    fit.add_argument("--image-size", type=int, default=256)
    fit.add_argument("--batch-size", type=int, default=8)
    fit.add_argument("--coreset-ratio", type=float, default=0.05)
    fit.add_argument("--validation-quantile", type=float, default=0.995)

    fit.add_argument(
        "--untrained-backbone", action="store_true",
        help="skip pretrained weights for offline smoke checks, not benchmark comparisons",
    )

    evaluate = subparsers.add_parser("evaluate", help="evaluate a checkpoint on public test data")
    evaluate.add_argument("category", type=Path)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--image-size", type=int, default=256)
    evaluate.add_argument("--batch-size", type=int, default=8)
    evaluate.add_argument(
        "--image-only", action="store_true", help="skip pixel metrics to reduce peak memory",
    )

    evaluate.add_argument(
        "--time-inference", action="store_true",
        help="measure CPU model time on actual evaluation batches",
    )
    evaluate.add_argument(
        "--scores-csv", type=Path, help="write a new CSV of per-image scores for error analysis",
    )
    evaluate.add_argument(
        "--reference-domain", help="report AUROC change from a named lighting domain"
    )

    benchmark = subparsers.add_parser("benchmark", help="benchmark checkpoint inference")
    benchmark.add_argument("--checkpoint", type=Path, required=True)
    benchmark.add_argument("--image-size", type=int, default=256)
    benchmark.add_argument("--batch-size", type=int, default=1)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "benchmark":
        model = PatchMemory.load(args.checkpoint)
        sample = torch.zeros(args.batch_size, 3, args.image_size, args.image_size)
        report = {
            "scope": "model_inference_only",
            "input": "synthetic_zeros",
            "input_shape": list(sample.shape),
            **benchmark_inference(model, sample),
        }
        print(json.dumps(report, indent=2))
        return

    manifest = discover_category(args.category)
    if args.command == "manifest":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(args.output, index=False)
        print(f"wrote {len(manifest)} samples to {args.output}")
        return
    if args.command == "audit":
        print(json.dumps(summarize_manifest(manifest), indent=2))
        return
    if args.command == "fit":
        _fit(args, manifest)
        return
    _evaluate(args, manifest)


def _fit(args: argparse.Namespace, manifest: pd.DataFrame) -> None:
    train = manifest[(manifest["split"] == "train") & (manifest["label"] == 0)]
    validation = manifest[(manifest["split"] == "validation") & (manifest["label"] == 0)]
    if train.empty:
        raise SystemExit("no normal training images found")
    train_loader = DataLoader(
        ManifestDataset(train, image_size=args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
    )
    extractor = ResNet18PatchExtractor(pretrained=False) if args.untrained_backbone else None
    model = PatchMemory(extractor, coreset_ratio=args.coreset_ratio)
    model.backbone_initialization = "random" if args.untrained_backbone else "imagenet_pretrained"
    model.fit_loader(train_loader)

    if not validation.empty:
        validation_loader = DataLoader(
            ManifestDataset(validation, image_size=args.image_size),
            batch_size=args.batch_size,
            shuffle=False,
        )
        scores: list[torch.Tensor] = []
        for images, _, _, _ in validation_loader:
            scores.append(model.predict(images).image_scores.cpu())
        model.calibrate_threshold(torch.cat(scores), quantile=args.validation_quantile)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.checkpoint)
    print(f"saved checkpoint to {args.checkpoint}")
    if model.threshold is not None:
        print(f"validation threshold: {model.threshold:.6f}")


def _evaluation_metadata(args: argparse.Namespace) -> dict[str, str | int]:
    with args.checkpoint.open("rb") as checkpoint_file:
        checkpoint_sha256 = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
    return {
        "category": args.category.name,
        "checkpoint_sha256": checkpoint_sha256,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
    }


def _write_scores_csv(
    output: Path,
    category: Path,
    test: pd.DataFrame,
    scores: np.ndarray,
    threshold: float | None,
) -> None:
    rows = test[["image_path", "split", "domain", "label"]].copy()
    rows["image_path"] = [
        Path(image).relative_to(category).as_posix() for image in rows["image_path"]
    ]
    rows["anomaly_score"] = scores
    rows["predicted_anomaly"] = scores > threshold if threshold is not None else None
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", encoding="utf-8", newline="") as stream:
            rows.to_csv(stream, index=False)
    except FileExistsError as exc:
        raise SystemExit(f"score CSV already exists: {output}") from exc


def _evaluate(args: argparse.Namespace, manifest: pd.DataFrame) -> None:
    test = manifest[manifest["split"].isin(["test", "test_public"])].reset_index(drop=True)
    if test.empty:
        raise SystemExit("no labeled public test images found")
    anomalous_rows = test["label"].to_numpy(dtype=bool)
    complete_masks = bool(test.loc[anomalous_rows, "mask_path"].notna().all())
    collect_pixels = complete_masks and not args.image_only
    model = PatchMemory.load(args.checkpoint)
    loader = DataLoader(
        ManifestDataset(test, image_size=args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
    )
    scores: list[np.ndarray] = []
    maps: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    batch_seconds: list[float] = []
    for images, _, batch_masks, _ in loader:
        if args.time_inference:
            start = time.perf_counter()
            prediction = model.predict(images)
            batch_seconds.append(time.perf_counter() - start)
        else:
            prediction = model.predict(images)
        scores.append(prediction.image_scores.cpu().numpy())
        if collect_pixels:
            maps.append(prediction.anomaly_maps.cpu().numpy())
            masks.append(batch_masks.numpy())
    all_scores = np.concatenate(scores)
    labels = test["label"].to_numpy(dtype=int)
    configuration = _evaluation_metadata(args)
    configuration["backbone_initialization"] = model.backbone_initialization
    report: dict[str, object] = {
        "configuration": configuration,
        "inputs": summarize_manifest(test),
        "image": binary_anomaly_metrics(labels, all_scores),
    }
    if batch_seconds:
        elapsed = sum(batch_seconds)
        report["inference_timing"] = {
            "scope": "cpu_model_predict_only",
            "warmup_batches": 0,
            "batches": len(batch_seconds),
            "images": len(test),
            "total_seconds": elapsed,
            "median_batch_ms": float(np.median(batch_seconds)) * 1000,
            "images_per_second": len(test) / elapsed if elapsed > 0 else None,
        }
    report["operating_point"] = (
        threshold_anomaly_metrics(labels, all_scores, threshold=model.threshold)
        if model.threshold is not None else None
    )
    if args.image_only:
        report["pixel_auroc_status"] = "disabled_by_request"
    elif not collect_pixels:
        report["pixel_auroc_status"] = "missing_anomaly_masks"
    else:
        all_masks = np.concatenate(masks)
        if len(np.unique(all_masks)) >= 2:
            report["pixel_auroc"] = pixel_auroc(all_masks, np.concatenate(maps))
            report["pixel_auroc_status"] = "computed"
        else:
            report["pixel_auroc_status"] = "single_pixel_class"
    domain_frame = test[["domain", "label"]].copy()
    domain_frame["score"] = all_scores
    grouped = metrics_by_domain(domain_frame, reference_domain=args.reference_domain)
    if args.reference_domain is not None:
        report["reference_domain"] = args.reference_domain
    report["domains"] = grouped.to_dict(orient="records")
    report["domain_metric_omissions"] = domain_metric_omissions(domain_frame)
    if args.scores_csv is not None:
        _write_scores_csv(args.scores_csv, args.category, test, all_scores, model.threshold)
    print(json.dumps(report, indent=2))
