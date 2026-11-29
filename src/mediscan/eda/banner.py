"""Drawing of the README banner: the same digits with swapped ink color and predictions."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

BG = "#0b1220"
TEXT = "#e5e7eb"
MUTED = "#94a3b8"
GOOD = "#4ade80"
BAD = "#f87171"


def draw_banner(items, path, title="MediScan",
                subtitle="Trustworthy ML across the full lifecycle",
                tagline="Group DRO  |  independent validation  |  drift monitoring"):
    """Draw the banner and save it as a PNG.

    Args:
        items: List of dicts with keys "original" and "swapped" (H x W x 3 float arrays in
            [0, 1], the same digit in its own ink and in the swapped ink), "pred_a" and
            "pred_b" (predictions of the baseline and debiased model on the swapped
            image) and "label" (the true digit).
        path: Output file path.
        title: Large title text.
        subtitle: Text under the title.
        tagline: Small text with the project keywords.

    Returns:
        The output path.
    """
    n = len(items)
    fig = plt.figure(figsize=(12.8, 3.2), dpi=100, facecolor=BG)

    fig.text(0.04, 0.64, title, color=TEXT, fontsize=40, fontweight="bold", va="center")
    fig.text(0.04, 0.44, subtitle, color=TEXT, fontsize=16, va="center")
    fig.text(0.04, 0.31, tagline, color=MUTED, fontsize=9.5, va="center")
    fig.text(0.04, 0.10, "Under each swapped digit: A = baseline, B = debiased prediction",
             color=MUTED, fontsize=8.5, va="center")

    x0, pitch, width = 0.52, 0.077, 0.066
    height = width * 12.8 / 3.2
    rows = {"original": 0.53, "swapped": 0.20}
    fig.text(x0 - 0.010, rows["original"] + height / 2, "original ink", color=MUTED,
             fontsize=9.5, ha="right", va="center")
    fig.text(x0 - 0.010, rows["swapped"] + height / 2, "ink swapped", color=MUTED,
             fontsize=9.5, ha="right", va="center")

    for i, item in enumerate(items):
        x = x0 + i * pitch
        for key, bottom in rows.items():
            ax = fig.add_axes([x, bottom, width, height])
            ax.imshow(item[key])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#334155")
        cx = x + width / 2
        for name, key, y in (("A", "pred_a", 0.115), ("B", "pred_b", 0.045)):
            ok = item[key] == item["label"]
            fig.text(cx, y, f"{name}: {item[key]} {'✓' if ok else '✗'}",
                     color=GOOD if ok else BAD, fontsize=10.5, ha="center", va="center",
                     fontweight="bold")

    fig.savefig(path, dpi=200, facecolor=BG)
    plt.close(fig)
    return path