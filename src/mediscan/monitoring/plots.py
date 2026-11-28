"""Figures for deployment monitoring and retraining."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from mediscan.eda.plots import save_figure
from mediscan.validation.report import TITLES

POLICY_STYLE = {"static": ("C0", "-o"), "periodic_3m": ("C1", "--s"),
                "trigger_based": ("C2", "-^")}


def plot_deployment(all_results):
    """Accuracy over the 6 months for each model and retraining policy.

    Dotted vertical lines mark the end of a month after which the policy retrained.
    """
    n = len(all_results)
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 4.6), squeeze=False, sharey=True)
    for ax, (model_name, policies) in zip(axes[0], all_results.items()):
        for policy_name, run in policies.items():
            color, style = POLICY_STYLE.get(policy_name, ("gray", "-o"))
            months = run["months"]
            x = list(range(1, len(months) + 1))
            ax.plot(x, [100 * m["accuracy"] for m in months], style, color=color,
                    label=policy_name)
            for i, m in enumerate(months, start=1):
                if m["retrained_after"]:
                    ax.axvline(i + 0.5, color=color, ls=":", lw=1.5)
        ax.axhline(90, color="orange", ls="--", lw=1, label="warning (90%)")
        ax.axhline(80, color="red", ls="--", lw=1, label="critical (80%)")
        ax.set(title=TITLES.get(model_name, model_name), xlabel="Month",
               xticks=range(1, 7), ylim=(75, 101))
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[0, -1].legend(loc="lower left", fontsize=8)
    fig.suptitle("Deployment simulation (dotted lines: retraining points)")
    return save_figure(fig, "deploy_accuracy.png")


def plot_label_free(static_runs):
    """Label-free signals (estimated rho and confidence) for the static runs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    first = next(iter(static_runs.values()))["months"]
    x = list(range(1, len(first) + 1))
    ax1.plot(x, [m["rho"] for m in first], "k--", label="true rho")
    for name, run in static_runs.items():
        ax1.plot(x, [m["rho_hat"] for m in run["months"]], "-o", label=f"{name}: rho_hat")
        ax2.plot(x, [m["mean_confidence"] for m in run["months"]], "-o", label=name)
    ax1.set(title="Estimated color-label correlation (no labels needed)", xlabel="Month",
            ylabel="rho", xticks=x, ylim=(0, 1.05))
    ax2.set(title="Mean prediction confidence", xlabel="Month", ylabel="Confidence",
            xticks=x)
    ax1.legend(fontsize=8)
    ax2.legend(fontsize=8)
    return save_figure(fig, "deploy_label_free_signals.png")