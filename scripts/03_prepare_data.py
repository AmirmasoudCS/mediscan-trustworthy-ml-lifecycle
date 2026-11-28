"""Stage 03: build versioned prepared datasets (v1.0, v1.1, v1.2) with FactFlow logging."""

import argparse
import json
from datetime import date

import torch

from mediscan import config as C
from mediscan.data.io import load_split
from mediscan.pipeline import report
from mediscan.pipeline.data_dict import dataset_to_dict, image_hashes, rho_of
from mediscan.pipeline.pipeline import VERSIONS, build_pipeline
from mediscan.utils.factflow import FactFlow

SPLITS = ["train", "val", "test_id", "test_ood1", "test_ood2"]
CHANGES = {
    "v1.0": f"Original Colored MNIST (rho={C.RHO_TRAIN}), integrity-checked and normalized",
    "v1.1": "v1.0 + 5,000 unbiased recolored/rotated copies of training images (10%)",
    "v1.2": "v1.1 + bias-aware sample weights (equal weight per color x digit cell)",
}
RECORDS_PATH = C.ARTIFACTS_DIR / "data_versions.json"


def check_leakage(raw, flow):
    """Count exact duplicate images between the training split and val/test splits."""
    train_hashes = image_hashes(raw["train"]["images"])
    result = {s: len(train_hashes & image_hashes(raw[s]["images"]))
              for s in ("val", "test_id")}
    print("exact duplicates with train:", result)
    flow.log_fact("data_preparation", "leakage_check", {
        "exact_duplicates_with_train": result,
    })


def update_records(record):
    """Insert or replace a version record and rewrite the JSON and Markdown tables."""
    records = []
    if RECORDS_PATH.exists():
        records = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))
    records = [r for r in records if r["version"] != record["version"]] + [record]
    records.sort(key=lambda r: r["version"])
    RECORDS_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")

    lines = ["# Data Versions", "",
             "| Version | Date | Changes | Train samples | rho (raw) | rho (effective) |",
             "|---|---|---|---|---|---|"]
    for r in records:
        lines.append(f"| {r['version']} | {r['date']} | {r['changes']} | {r['n_train']} "
                     f"| {r['rho_train']:.3f} | {r['rho_effective']:.3f} |")
    (C.DOCS_DIR / "data_versions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return records


def compact(prepared):
    """Store images as float16 to halve the file size (exact for 8-bit intensities)."""
    out = {}
    for split, data in prepared.items():
        data = dict(data)
        data["images"] = data["images"].half()
        out[split] = data
    return out


def build_version(version, raw, flow):
    """Run the pipeline for one version, save it, and log it."""
    pipe = build_pipeline(version, flow)
    others = {k: v for k, v in raw.items() if k != "train"}
    train, others, _ = pipe.fit_transform(raw["train"], others)
    prepared = {"train": train, **others}
    torch.save(compact(prepared), C.PREPARED_DIR / f"colored_mnist_{version}.pt")

    record = {
        "version": version,
        "date": date.today().isoformat(),
        "changes": CHANGES[version],
        "n_train": len(train["labels"]),
        "rho_train": round(rho_of(train), 4),
        "rho_effective": round(rho_of(train, weighted=True), 4),
    }
    print(record)
    flow.log_fact("data_preparation", "version_created", {
        "version": version,
        "changes": CHANGES[version],
        "n_train": record["n_train"],
        "rho_after": record["rho_train"],
        "rho_effective": record["rho_effective"],
    })
    records = update_records(record)
    report.plot_rho_by_version(records)
    if version == "v1.1":
        report.plot_augmentation_examples(train)
    if version == "v1.2":
        report.plot_weight_table(train)


def main():
    """Parse arguments and build the requested data versions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="all", choices=[*VERSIONS, "all"])
    args = parser.parse_args()

    flow = FactFlow(C.FACTFLOW_PATH)
    raw = {s: dataset_to_dict(load_split(s)) for s in SPLITS}
    check_leakage(raw, flow)
    for version in (VERSIONS if args.version == "all" else [args.version]):
        build_version(version, raw, flow)


if __name__ == "__main__":
    main()