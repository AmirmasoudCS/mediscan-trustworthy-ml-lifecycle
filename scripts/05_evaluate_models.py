"""Stage 05: compare models (Table 1), apply temperature scaling, and plot results."""

import json

import torch.nn.functional as F

from mediscan import config as C
from mediscan.data.io import load_prepared
from mediscan.evaluation import metrics as M
from mediscan.evaluation import plots as P
from mediscan.training.configs import ABLATIONS
from mediscan.training.trainer import get_device, load_model, predict_logits
from mediscan.utils.factflow import FactFlow

DISPLAY = {"baseline": "A (Baseline)", "debiased": "B (Debiased)"}
TESTS = ("test_id", "test_ood1", "test_ood2")
TARGET_IMPROVEMENT = 0.15


def pct(x):
    """Format a fraction as a percentage string."""
    return f"{100 * x:.1f}%"


def evaluate_model(name, prepared, device):
    """Evaluate one saved model on the test sets, before and after calibration.

    Temperature scaling (post-processing) is fitted on the validation split with
    group-balancing weights, so the calibration is not dominated by the biased majority
    groups. It changes confidence only, never the predicted class.
    """
    model, _, ckpt = load_model(name, device)
    val = prepared["val"]
    val_logits = predict_logits(model, val["images"], device)
    temperature = M.fit_temperature(val_logits, val["labels"], val["weights"])

    row = {"name": name, "display": DISPLAY.get(name, name),
           "train_seconds": ckpt["train_seconds"], "best_epoch": ckpt["best_epoch"],
           "temperature": round(temperature, 4)}
    for split in TESTS:
        data = prepared[split]
        logits = predict_logits(model, data["images"], device)
        row[f"acc_{split}"] = M.accuracy(logits, data["labels"])
        row[f"ece_{split}_raw"] = M.expected_calibration_error(
            F.softmax(logits, 1), data["labels"])
        row[f"ece_{split}_cal"] = M.expected_calibration_error(
            F.softmax(logits / temperature, 1), data["labels"])
    return row


def mean_ood(row):
    """Mean of OOD-1 and OOD-2 accuracy."""
    return (row["acc_test_ood1"] + row["acc_test_ood2"]) / 2


def write_markdown(rows):
    """Write docs/results_table1.md and return the A-vs-B success summary."""
    by_name = {r["name"]: r for r in rows}
    lines = ["# Model Comparison (Table 1)", "",
             "Gap = ID accuracy minus OOD accuracy (in percentage points).", "",
             "| Model | ID acc | OOD-1 acc | OOD-2 acc | Gap ID-OOD1 | Gap ID-OOD2 "
             "| Train time (s) |", "|---|---|---|---|---|---|---|"]
    for name in ("baseline", "debiased"):
        r = by_name.get(name)
        if r is None:
            continue
        lines.append(
            f"| {r['display']} | {pct(r['acc_test_id'])} | {pct(r['acc_test_ood1'])} "
            f"| {pct(r['acc_test_ood2'])} "
            f"| {100 * (r['acc_test_id'] - r['acc_test_ood1']):.1f} "
            f"| {100 * (r['acc_test_id'] - r['acc_test_ood2']):.1f} "
            f"| {r['train_seconds']:.0f} |")

    summary = None
    if "baseline" in by_name and "debiased" in by_name:
        gain = mean_ood(by_name["debiased"]) - mean_ood(by_name["baseline"])
        passed = gain >= TARGET_IMPROVEMENT
        summary = {"mean_ood_gain_points": round(100 * gain, 2), "target_points": 15,
                   "passed": passed}
        lines += ["", f"Mean OOD accuracy gain of B over A: **{100 * gain:+.1f} points** "
                      f"(target >= 15): **{'PASS' if passed else 'FAIL'}**"]

    lines += ["", "## Post-processing: temperature scaling (ECE, lower is better)", "",
              "| Model | T | ECE ID raw | ECE ID calibrated | ECE OOD-1 raw "
              "| ECE OOD-1 calibrated |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['display']} | {r['temperature']:.2f} | {r['ece_test_id_raw']:.3f} "
            f"| {r['ece_test_id_cal']:.3f} | {r['ece_test_ood1_raw']:.3f} "
            f"| {r['ece_test_ood1_cal']:.3f} |")

    lines += ["", "## All models (ablations)", "",
              "| Model | ID | OOD-1 | OOD-2 | Mean OOD | Best epoch |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['display']} | {pct(r['acc_test_id'])} "
                     f"| {pct(r['acc_test_ood1'])} | {pct(r['acc_test_ood2'])} "
                     f"| {pct(mean_ood(r))} | {r['best_epoch']} |")
    (C.DOCS_DIR / "results_table1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    """Evaluate all trained models and write the tables, figures, and FactFlow facts."""
    device = get_device()
    prepared = load_prepared("v1.2")  # test sets are identical in every version
    names = [n for n in ["baseline", "debiased", *ABLATIONS]
             if (C.ARTIFACTS_DIR / f"model_{n}.pth").exists()]
    rows = [evaluate_model(n, prepared, device) for n in names]

    summary = write_markdown(rows)
    (C.ARTIFACTS_DIR / "model_comparison.json").write_text(
        json.dumps({"models": rows, "a_vs_b": summary}, indent=2), encoding="utf-8")
    (C.ARTIFACTS_DIR / "calibration.json").write_text(
        json.dumps({r["name"]: r["temperature"] for r in rows}, indent=2), encoding="utf-8")

    P.plot_model_comparison(rows)
    histories = {}
    for n in ("baseline", "debiased"):
        path = C.ARTIFACTS_DIR / f"train_{n}.json"
        if path.exists():
            histories[n] = json.loads(path.read_text(encoding="utf-8"))["history"]
    if histories:
        P.plot_training_curves(histories)

    flow = FactFlow(C.FACTFLOW_PATH)
    flow.log_fact("modeling", "post_processing_applied", {
        "method": "temperature_scaling",
        "fit_on": "validation split with group-balancing weights",
        "temperatures": {r["name"]: r["temperature"] for r in rows}})
    flow.log_fact("modeling", "model_comparison", {
        "models": {r["name"]: {k: round(r[k], 4) for k in
                               ("acc_test_id", "acc_test_ood1", "acc_test_ood2")}
                   for r in rows},
        "a_vs_b": summary})
    for r in rows:
        print(r["display"], {k: round(r[k], 4) for k in
                             ("acc_test_id", "acc_test_ood1", "acc_test_ood2")})
    print(summary)


if __name__ == "__main__":
    main()