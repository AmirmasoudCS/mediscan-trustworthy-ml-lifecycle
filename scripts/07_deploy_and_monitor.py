"""Stage 07: deployment simulation, drift monitoring, and retraining strategies (Task 6)."""

import argparse
import json

import torch
from torchvision import datasets, transforms

from mediscan import config as C
from mediscan.data.io import load_prepared, load_stream
from mediscan.monitoring import plots
from mediscan.monitoring.monitor import DriftMonitor
from mediscan.monitoring.retraining import (
    PeriodicPolicy, StaticPolicy, TriggerPolicy, run_policy)
from mediscan.monitoring.simulator import reproduce_stream_indices, verify_indices
from mediscan.pipeline.augmentations import make_generator
from mediscan.training.trainer import get_device, load_model
from mediscan.utils.factflow import FactFlow

# Relative rule: a drop from the first month after (re)deployment. Added on top of the
# brief's absolute thresholds (90% warning, 80% critical).
MONITOR_KWARGS = {"relative_warning": 0.03, "relative_critical": 0.08}


def write_markdown(all_results):
    """Write docs/deployment_table2.md: monthly tables and the policy comparison."""
    lines = ["# Deployment Simulation (Table 2)", "",
             "Alert (brief) uses only the absolute thresholds (90% warning, 80% critical). "
             "Alert (+relative) also flags a drop of more than 3 / 8 points from the first "
             "month. rho_hat is estimated from predictions without labels.", ""]
    for model, policies in all_results.items():
        static = policies["static"]["months"]
        brief = DriftMonitor()
        lines += [f"## {model}", "",
                  "| Month | rho | Accuracy | Alert (brief) | Alert (+relative) "
                  "| Mean confidence | rho_hat |", "|---|---|---|---|---|---|---|"]
        for m in static:
            status_brief, _ = brief.check(m["month"], m["accuracy"])
            lines.append(f"| {m['month']} | {m['rho']} | {100 * m['accuracy']:.1f}% "
                         f"| {status_brief} | {m['status']} | {m['mean_confidence']:.3f} "
                         f"| {m['rho_hat']:.2f} |")
        lines += ["", "| Policy | Retrainings | Mean accuracy | Min accuracy | Last month |",
                  "|---|---|---|---|---|"]
        for name, run in policies.items():
            accs = [m["accuracy"] for m in run["months"]]
            n_retrain = sum(m["retrained_after"] for m in run["months"])
            lines.append(f"| {name} | {n_retrain} | {100 * sum(accs) / len(accs):.1f}% "
                         f"| {100 * min(accs):.1f}% | {100 * accs[-1]:.1f}% |")
        lines.append("")
    lines += ["After a retraining, later months are evaluated only on images that were not "
              "used for it, so the evaluation set is smaller (`n_eval` in the JSON report).", ""]
    (C.DOCS_DIR / "deployment_table2.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    """Simulate deployment for each model under three retraining policies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["debiased", "baseline"])
    parser.add_argument("--replay", type=int, default=10_000,
                        help="original training samples mixed into every retraining")
    args = parser.parse_args()

    device = get_device()
    stream = load_stream()
    pool = datasets.MNIST(C.DATA_DIR, train=False, download=True,
                          transform=transforms.ToTensor())
    indices = reproduce_stream_indices(len(pool), C.DRIFT_SCHEDULE, C.STREAM_SEED)
    verify_indices(stream, pool, indices, C.STREAM_SEED)

    train = load_prepared("v1.2")["train"]
    pick = torch.randperm(len(train["labels"]), generator=make_generator(0))[:args.replay]
    replay = (train["images"][pick], train["labels"][pick])

    policies = [StaticPolicy(), PeriodicPolicy(3), TriggerPolicy()]
    all_results = {}
    for name in args.models:
        base, _, _ = load_model(name, device)
        all_results[name] = {}
        for policy in policies:
            print(f"{name} / {policy.name}")
            run = run_policy(base, policy, stream, indices, replay, device, MONITOR_KWARGS)
            all_results[name][policy.name] = run
            print("  accuracy:", [round(m["accuracy"], 3) for m in run["months"]],
                  "status:", [m["status"] for m in run["months"]])

    write_markdown(all_results)
    plots.plot_deployment(all_results)
    plots.plot_label_free({n: p["static"] for n, p in all_results.items()})

    report = {"deployed_model": "debiased", "monitor_settings": {
        "warning": 0.9, "critical": 0.8, **MONITOR_KWARGS}, "results": all_results}
    (C.ARTIFACTS_DIR / "monitoring_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    flow = FactFlow(C.FACTFLOW_PATH)
    flow.log_fact("deployment_monitoring", "deployment_simulated", {
        name: {"static_accuracy_per_month": [round(m["accuracy"], 4)
                                             for m in p["static"]["months"]],
               "static_alerts": p["static"]["report"]["total_alerts"]}
        for name, p in all_results.items()})
    flow.log_fact("deployment_monitoring", "retraining_strategy_selected", {
        "strategy": "trigger_based",
        "details": "see docs/retraining_strategy.md and docs/deployment_table2.md",
        "retrainings": {name: {pn: sum(m["retrained_after"] for m in run["months"])
                               for pn, run in p.items()}
                        for name, p in all_results.items()}})


if __name__ == "__main__":
    main()