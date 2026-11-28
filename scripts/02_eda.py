"""Stage 02: exploratory data analysis, bias identification, and FactFlow logging."""

import torch

from mediscan import config as C
from mediscan.data.io import load_split, load_stream
from mediscan.eda import plots
from mediscan.utils.factflow import FactFlow


def main():
    """Generate the EDA figures and log the detected biases."""
    flow = FactFlow(C.FACTFLOW_PATH)
    names = ["train", "val", "test_id", "test_ood1", "test_ood2"]
    splits = {n: load_split(n) for n in names}
    stream = load_stream()
    train = splits["train"]

    figures = [
        plots.plot_class_distribution(train),
        plots.plot_color_distribution(train),
        plots.plot_color_shape_matrix(train),
        plots.plot_sample_images(train),
        plots.plot_brightness(train),
        plots.plot_digit_size(train),
        plots.plot_aspect_ratio(train),
        plots.plot_off_diagonal(train),
        plots.plot_rho_across_sets(splits),
        plots.plot_drift_stream(stream),
        plots.plot_shortcut_strength(train),
        plots.plot_class_balance_across_splits(
            {n: splits[n] for n in ("train", "val", "test_id")}),
    ]
    for path in figures:
        print("saved", path.name)

    rho_train = plots.measured_rho(train)
    class_counts = torch.bincount(train.labels, minlength=10)
    imbalance = class_counts.min().item() / class_counts.max().item()
    rho_stream = [round(plots.measured_rho(m["data"]), 3) for m in stream]
    p_red = [round((train.colors[train.labels == d] == 0).float().mean().item(), 3)
             for d in range(10)]
    area, _ = plots.digit_stats(train)
    colors = train.colors.numpy()
    mean_area = {name: round(float(area[colors == c].mean()), 1)
                 for c, name in enumerate(plots.COLOR_NAMES)}

    flow.log_fact("data_understanding", "bias_detected", {
        "bias_type": "social",
        "description": "Ink color is strongly correlated with digit group (patient type)",
        "measured_rho_train": round(rho_train, 3),
        "p_red_given_digit": p_red,
        "severity": "high",
    })
    flow.log_fact("data_understanding", "bias_detected", {
        "bias_type": "demographic",
        "description": "Class balance check (min/max class count ratio)",
        "min_max_ratio": round(imbalance, 3),
        "severity": "low" if imbalance > 0.8 else "medium",
    })
    flow.log_fact("data_understanding", "bias_detected", {
        "bias_type": "temporal",
        "description": "Color-label correlation drifts over the deployment stream",
        "measured_rho_per_month": rho_stream,
        "severity": "high",
    })
    flow.log_fact("data_understanding", "bias_detected", {
        "bias_type": "underspecification",
        "description": ("Color and shape both predict the label on training data, "
                        "so the task does not identify which one a model should use"),
        "color_only_accuracy_train": round(rho_train, 3),
        "severity": "high",
    })
    flow.log_fact("data_understanding", "observation", {
        "description": ("Mean digit size differs between ink colors; check the per-digit "
                        "boxplot in figure 06 (likely class composition, e.g. the thin "
                        "digit 1 is mostly red)"),
        "mean_active_pixels": mean_area,
    })
    flow.log_fact("data_understanding", "eda_completed", {
        "figures": [p.name for p in figures],
    })


if __name__ == "__main__":
    main()