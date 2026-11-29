"""Drawing of the README banner: the same digits with swapped ink color and predictions."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

BG = "#0b1220"
MUTED = "#94a3b8"
GOOD = "#4ade80"
BAD = "#f87171"

WIDTH, HEIGHT = 12.8, 2.8  # figure size in inches
LABEL_RIGHT = 1.05  # right edge of the row labels
GRID_X0 = 1.2  # left edge of the first digit
IMAGE = 0.92  # side of one digit image
IMAGE_ROWS = {"original": 1.74, "swapped": 0.72}  # bottom edge of each image row
TEXT_ROWS = {"pred_a": 0.53, "pred_b": 0.23}  # vertical center of each text row


def draw_banner(items, path):
    """Draw the banner and save it as a PNG.

    Four rows are drawn: the digits in their own ink, the same digits with swapped ink,
    and the prediction of the baseline and the debiased model on the swapped digits.

    Args:
        items: List of dicts with keys "original" and "swapped" (H x W x 3 float arrays in
            [0, 1]), "pred_a" and "pred_b" (predictions of the baseline and the debiased
            model on the swapped image) and "label" (the true digit).
        path: Output file path.

    Returns:
        The output path.
    """
    n = len(items)
    pitch = (WIDTH - GRID_X0 - 0.15) / n
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=100, facecolor=BG)

    def label(text, y):
        fig.text(LABEL_RIGHT / WIDTH, y / HEIGHT, text, color=MUTED, fontsize=10,
                 ha="right", va="center")

    label("original ink", IMAGE_ROWS["original"] + IMAGE / 2)
    label("ink swapped", IMAGE_ROWS["swapped"] + IMAGE / 2)
    label("baseline", TEXT_ROWS["pred_a"])
    label("debiased", TEXT_ROWS["pred_b"])

    for i, item in enumerate(items):
        x = GRID_X0 + i * pitch
        for key, bottom in IMAGE_ROWS.items():
            ax = fig.add_axes([x / WIDTH, bottom / HEIGHT, IMAGE / WIDTH, IMAGE / HEIGHT])
            ax.imshow(item[key])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#334155")
        for key, y in TEXT_ROWS.items():
            ok = item[key] == item["label"]
            fig.text((x + IMAGE / 2) / WIDTH, y / HEIGHT,
                     f"{item[key]} {'✓' if ok else '✗'}",
                     color=GOOD if ok else BAD, fontsize=12, ha="center", va="center",
                     fontweight="bold")

    fig.savefig(path, dpi=200, facecolor=BG)
    plt.close(fig)
    return path