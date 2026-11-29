"""Stage 08: build the README banner from real model predictions.

Picks digits with a typical ink color where the baseline is right, but wrong once the
ink color is swapped, while the debiased model stays right in both cases.
"""

import torch
from torchvision import datasets, transforms

from mediscan import config as C
from mediscan.data.colored_mnist import make_colored_mnist
from mediscan.eda.banner import draw_banner
from mediscan.pipeline.augmentations import make_generator, recolor, to_gray
from mediscan.training.trainer import get_device, load_model, predict_logits

BANNER_SEED = 7
N_DIGITS = 10


def pick_examples(order, masks, labels, n):
    """Choose n sample indices: strictest mask first, distinct digits first."""
    chosen, used = [], set()
    for allow_repeat in (False, True):
        for mask in masks:
            for i in order[mask[order]].tolist():
                if len(chosen) == n:
                    return chosen
                if i in chosen or (not allow_repeat and labels[i].item() in used):
                    continue
                chosen.append(i)
                used.add(labels[i].item())
    return chosen


def main():
    """Select examples with real predictions and draw reports/figures/banner.png."""
    device = get_device()
    mnist_test = datasets.MNIST(C.DATA_DIR, train=False, download=True,
                                transform=transforms.ToTensor())
    ds = make_colored_mnist(mnist_test, 0.5, seed=BANNER_SEED)
    swapped = recolor(to_gray(ds.images), 1 - ds.colors)

    model_a, _, _ = load_model("baseline", device)
    model_b, _, _ = load_model("debiased", device)
    a_orig = predict_logits(model_a, ds.images, device).argmax(1)
    a_swap = predict_logits(model_a, swapped, device).argmax(1)
    b_orig = predict_logits(model_b, ds.images, device).argmax(1)
    b_swap = predict_logits(model_b, swapped, device).argmax(1)

    y = ds.labels
    b_ok = (b_orig == y) & (b_swap == y)
    strict = ds.aligned & (a_orig == y) & (a_swap != y) & b_ok
    relaxed = (a_swap != y) & b_ok
    masks = [strict, relaxed, b_ok]
    print("candidates:", [int(m.sum()) for m in masks])

    order = torch.randperm(len(y), generator=make_generator(BANNER_SEED))
    chosen = pick_examples(order, masks, y, N_DIGITS)
    chosen.sort(key=lambda i: int(y[i]))
    items = [{
        "original": ds.images[i].permute(1, 2, 0).numpy(),
        "swapped": swapped[i].permute(1, 2, 0).numpy(),
        "pred_a": int(a_swap[i]), "pred_b": int(b_swap[i]), "label": int(y[i]),
    } for i in chosen]

    path = draw_banner(items, C.FIGURES_DIR / "banner.png")
    print("saved", path)


if __name__ == "__main__":
    main()