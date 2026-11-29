"""Validation criteria, decision rule, and Markdown rendering of the decision form."""

CRITERIA = [
    {"key": "id_acc", "label": "ID Accuracy", "op": ">=", "threshold": 0.95,
     "key_metric": True, "kind": "pct"},
    {"key": "ood1_acc", "label": "OOD-1 Accuracy", "op": ">=", "threshold": 0.85,
     "key_metric": True, "kind": "pct"},
    {"key": "ood2_acc", "label": "OOD-2 Accuracy", "op": ">=", "threshold": 0.70,
     "key_metric": True, "kind": "pct"},
    {"key": "fairness_gap", "label": "Fairness Gap", "op": "<=", "threshold": 0.05,
     "key_metric": True, "kind": "pct"},
    {"key": "ece", "label": "ECE", "op": "<=", "threshold": 0.05,
     "key_metric": False, "kind": "ece"},
    {"key": "robustness", "label": "Robustness (Gaussian noise)", "op": ">=",
     "threshold": 0.80, "key_metric": False, "kind": "pct"},
    {"key": "faithfulness", "label": "Faithfulness", "op": ">=", "threshold": 0.60,
     "key_metric": False, "kind": "corr"},
]

TITLES = {"baseline": "MediScanCNN-Baseline v1.0", "debiased": "MediScanCNN-Debiased v1.0"}


def fmt(value, kind):
    """Format a metric value for display."""
    if kind == "pct":
        return f"{100 * value:.1f}%"
    return f"{value:.3f}" if kind == "ece" else f"{value:.2f}"


def evaluate_criteria(results):
    """Compare measured results with the thresholds.

    Returns:
        List of dict rows with label, threshold text, result text, passed, key_metric.
    """
    rows = []
    for c in CRITERIA:
        value = results[c["key"]]
        passed = value >= c["threshold"] if c["op"] == ">=" else value <= c["threshold"]
        symbol = "≥" if c["op"] == ">=" else "≤"
        rows.append({
            "label": c["label"], "key_metric": c["key_metric"], "passed": passed,
            "threshold": f"{symbol} {fmt(c['threshold'], c['kind'])}",
            "result": fmt(value, c["kind"]),
        })
    return rows


def decide(rows):
    """Apply the decision rule.

    APPROVED: every criterion is met. REJECTED: a key criterion (ID, OOD-1, OOD-2
    accuracy, or the fairness gap) is not met. CONDITIONALLY APPROVED: only secondary
    criteria (ECE, robustness, faithfulness) are not met.
    """
    failed = [r for r in rows if not r["passed"]]
    if not failed:
        return "APPROVED", failed
    if any(r["key_metric"] for r in failed):
        return "REJECTED", failed
    return "CONDITIONALLY APPROVED", failed


def comments_for(decision, failed):
    """Generate the comment text for the decision form."""
    names = ", ".join(r["label"] for r in failed)
    if decision == "APPROVED":
        return ("All criteria are met. Implement drift monitoring before deployment "
                "(see the deployment stage).")
    if decision == "CONDITIONALLY APPROVED":
        return (f"Key criteria (accuracy and fairness) are met, but these are not: {names}. Deploy only "
                "with drift monitoring in place and a plan to address them.")
    return (f"Key criteria not met: {names}. The model must not be deployed in its "
            "current form (the project is stopped if OOD accuracy is below 70%).")


def render_markdown(name, results, rows, decision, comments, validator, today):
    """Render the decision form plus the supporting evidence as Markdown."""
    title = TITLES.get(name, f"MediScanCNN-{name}")
    lines = [
        "## Model Validation Decision", "",
        f"**Model:** {title}", f"**Validator:** {validator}", f"**Date:** {today}", "",
        "### Results Summary", "",
        "| Metric | Threshold | Result | Status |", "|--------|-----------|--------|--------|",
    ]
    for r in rows:
        lines.append(f"| {r['label']} | {r['threshold']} | {r['result']} "
                     f"| {'PASS' if r['passed'] else 'FAIL'} |")
    lines += ["", f"### Decision: {decision}", "", "### Comments", "", comments, "",
              "## Supporting Evidence", "", "### Fairness audit (rho = 0.5 test set)", "",
              "| Group | Samples | Accuracy |", "|---|---|---|"]
    for g in results["fairness_audit"]:
        lines.append(f"| {g['group']} | {g['n']} | {100 * g['accuracy']:.1f}% |")

    lines += ["", "### OOD stress test", "", "| rho | Accuracy |", "|---|---|"]
    for rho, acc in results["ood_stress"].items():
        lines.append(f"| {rho} | {100 * acc:.1f}% |")

    lines += ["", "### Gaussian noise sweep (rho = 0.5 set)", "",
              "| Noise sigma | Accuracy |", "|---|---|"]
    for sigma, acc in results["noise_sweep"].items():
        lines.append(f"| {sigma} | {100 * acc:.1f}% |")

    lines += ["", "### Additional measurements", "",
              f"- Color-flip consistency (prediction unchanged when red and green are "
              f"swapped): {100 * results['color_flip_consistency']:.1f}%",
              f"- ECE before temperature scaling (ID): {results['ece_raw']:.3f}",
              f"- Temperature used: {results['temperature']:.3f}",
              f"- Accuracy gap ID - OOD-1: "
              f"{100 * (results['id_acc'] - results['ood1_acc']):.1f} points",
              "", "Figures: `reports/figures/val_*.png`", ""]
    return "\n".join(lines)