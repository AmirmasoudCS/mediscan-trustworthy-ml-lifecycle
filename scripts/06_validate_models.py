"""Stage 06: independent model validation (Task 5).

The validator works only from saved checkpoints and from validation data built here
with its own seeds, so nothing in this stage is shared with the training or model
selection data. Run it as a team member who did not train the models.
"""

import argparse
import json
from datetime import date

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

from mediscan import config as C
from mediscan.data.colored_mnist import make_colored_mnist
from mediscan.evaluation.metrics import accuracy, expected_calibration_error
from mediscan.pipeline.augmentations import add_gaussian_noise, make_generator
from mediscan.training.trainer import get_device, load_model, predict_logits
from mediscan.utils.factflow import FactFlow
from mediscan.validation import checks, plots, report

VALIDATOR_SEED = 2024
STRESS_RHOS = sorted({C.RHO_TRAIN, 0.9, 0.7, 0.5, 0.3, 0.1}, reverse=True)
NOISE_SIGMAS = [0.0, 0.1, 0.2, 0.3, 0.5]
ROBUSTNESS_SIGMA = 0.2
FAITHFULNESS_SAMPLES = 200


def build_validation_sets():
    """Recolor the MNIST test images at each stress rho with validator-only seeds."""
    mnist_test = datasets.MNIST(C.DATA_DIR, train=False, download=True,
                                transform=transforms.ToTensor())
    return {rho: make_colored_mnist(mnist_test, rho, seed=VALIDATOR_SEED + i)
            for i, rho in enumerate(STRESS_RHOS)}


def validate_model(name, sets, temperature, device):
    """Run every validation check for one model and return the results dict."""
    model, _, _ = load_model(name, device)
    logits = {rho: predict_logits(model, ds.images, device) for rho, ds in sets.items()}

    id_set, ood1_set, ood2_set = sets[C.RHO_TRAIN], sets[0.5], sets[0.1]
    id_probs_raw = F.softmax(logits[C.RHO_TRAIN], 1)
    id_probs_cal = F.softmax(logits[C.RHO_TRAIN] / temperature, 1)
    # Fairness is audited on the balanced rho = 0.5 set: at a high train rho the
    # minority cells of the ID set are too small for a stable group accuracy.
    audit, gap = checks.fairness_audit(
        logits[0.5].argmax(1), ood1_set.labels, ood1_set.colors)

    gen = make_generator(VALIDATOR_SEED)
    noise_sweep = {}
    for sigma in NOISE_SIGMAS:
        noisy = add_gaussian_noise(ood1_set.images, sigma, gen)
        noise_sweep[str(sigma)] = accuracy(predict_logits(model, noisy, device),
                                           ood1_set.labels)

    pick = torch.randperm(len(ood1_set), generator=make_generator(VALIDATOR_SEED))
    pick = pick[:FAITHFULNESS_SAMPLES]
    return {
        "id_acc": accuracy(logits[C.RHO_TRAIN], id_set.labels),
        "ood1_acc": accuracy(logits[0.5], ood1_set.labels),
        "ood2_acc": accuracy(logits[0.1], ood2_set.labels),
        "fairness_gap": gap,
        "fairness_audit": audit,
        "ece": expected_calibration_error(id_probs_cal, id_set.labels),
        "ece_raw": expected_calibration_error(id_probs_raw, id_set.labels),
        "temperature": temperature,
        "robustness": noise_sweep[str(ROBUSTNESS_SIGMA)],
        "noise_sweep": noise_sweep,
        "faithfulness": checks.faithfulness_correlation(
            model, ood1_set.images[pick], device, seed=VALIDATOR_SEED),
        "color_flip_consistency": checks.color_flip_consistency(
            model, ood1_set.images, device),
        "ood_stress": {str(rho): accuracy(logits[rho], sets[rho].labels)
                       for rho in STRESS_RHOS},
        "reliability_raw": checks.reliability_bins(id_probs_raw, id_set.labels),
        "reliability_cal": checks.reliability_bins(id_probs_cal, id_set.labels),
    }


def main():
    """Validate the requested models and write decision forms, figures, and facts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["baseline", "debiased"])
    parser.add_argument("--validator", default="[validator name]")
    args = parser.parse_args()

    device = get_device()
    sets = build_validation_sets()
    cal_path = C.ARTIFACTS_DIR / "calibration.json"
    temps = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}

    all_results, decisions = {}, {}
    today = date.today().isoformat()
    for name in args.models:
        res = validate_model(name, sets, temps.get(name, 1.0), device)
        rows = report.evaluate_criteria(res)
        decision, failed = report.decide(rows)
        comments = report.comments_for(decision, failed)
        text = report.render_markdown(name, res, rows, decision, comments,
                                      args.validator, today)
        (C.DOCS_DIR / f"validation_{name}.md").write_text(text, encoding="utf-8")
        all_results[name], decisions[name] = res, decision
        print(f"{name}: {decision}")
        for r in rows:
            print(f"  {r['label']:32s} {r['threshold']:>9s} {r['result']:>8s} "
                  f"{'PASS' if r['passed'] else 'FAIL'}")

    plots.plot_ood_stress(all_results)
    plots.plot_noise_sweep(all_results)
    plots.plot_calibration(all_results)

    ood1 = sets[0.5]
    idx = [torch.nonzero(ood1.labels == d)[0].item() for d in range(8)]
    sample = ood1.images[idx]
    attrs = {}
    for name in args.models:
        model, _, _ = load_model(name, device)
        attrs[name] = checks.input_attribution(model, sample, device)[0]
    plots.plot_saliency(sample, attrs)

    (C.ARTIFACTS_DIR / "validation_results.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8")
    FactFlow(C.FACTFLOW_PATH).log_fact("evaluation", "validation_completed", {
        "validator": args.validator, "decisions": decisions,
        "metrics": {n: {k: round(r[k], 4) for k in
                        ("id_acc", "ood1_acc", "ood2_acc", "fairness_gap", "ece",
                         "robustness", "faithfulness", "color_flip_consistency")}
                    for n, r in all_results.items()}})


if __name__ == "__main__":
    main()