"""Independent validation checks: fairness, calibration bins, faithfulness, color flips."""

import torch

from mediscan.pipeline.augmentations import recolor, to_gray
from mediscan.training.trainer import predict_logits


def fairness_audit(preds, labels, colors):
    """Accuracy per (ink color, digit group) cell.

    Args:
        preds: Predicted labels, shape (N,).
        labels: True labels, shape (N,).
        colors: Ink colors (0 red, 1 green), shape (N,).

    Returns:
        Tuple (list of dict rows with group, n, accuracy; gap = max - min accuracy).
    """
    cells = {
        "red / digits 0-4": (colors == 0) & (labels < 5),
        "red / digits 5-9": (colors == 0) & (labels >= 5),
        "green / digits 0-4": (colors == 1) & (labels < 5),
        "green / digits 5-9": (colors == 1) & (labels >= 5),
    }
    rows = []
    for name, mask in cells.items():
        n = int(mask.sum())
        acc = (preds[mask] == labels[mask]).float().mean().item() if n else float("nan")
        rows.append({"group": name, "n": n, "accuracy": acc})
    accs = [r["accuracy"] for r in rows if r["n"] > 0]
    return rows, max(accs) - min(accs)


def reliability_bins(probs, labels, n_bins=10):
    """Mean confidence and accuracy of each non-empty confidence bin."""
    conf, pred = probs.max(1)
    correct = (pred == labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    out = {"conf": [], "acc": [], "n": []}
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            out["conf"].append(conf[mask].mean().item())
            out["acc"].append(correct[mask].mean().item())
            out["n"].append(int(mask.sum()))
    return out


def input_attribution(model, images, device):
    """Gradient x input attribution of the predicted-class logit, summed over channels.

    Returns:
        Tuple (attribution (B, H, W), predicted-class logit (B,), predicted class (B,)).
    """
    model.eval()
    x = images.clone().to(device).requires_grad_(True)
    logits = model(x)
    cls = logits.argmax(1)
    chosen = logits.gather(1, cls[:, None]).squeeze(1)
    grad, = torch.autograd.grad(chosen.sum(), x)
    attr = (grad * x.detach()).sum(1)
    return attr.cpu(), chosen.detach().cpu(), cls.cpu()


def faithfulness_correlation(model, images, device, n_subsets=100, fraction=0.15,
                             seed=0, chunk=20):
    """Correlation between attribution mass and the logit drop when pixels are removed.

    For each image, random subsets of pixels (a given fraction) are set to zero. The
    attribution summed over the removed pixels should correlate with the drop in the
    predicted-class logit; the Pearson correlation is averaged over images.

    Args:
        model: Trained model.
        images: Tensor (N, 3, 28, 28) on the CPU.
        device: Torch device.
        n_subsets: Random pixel subsets per image.
        fraction: Fraction of pixels removed in each subset.
        seed: Random seed.
        chunk: Images processed at once.

    Returns:
        Mean per-image faithfulness correlation (float).
    """
    gen = torch.Generator().manual_seed(seed)
    corrs = []
    for start in range(0, len(images), chunk):
        batch = images[start:start + chunk]
        attr, base, cls = input_attribution(model, batch, device)
        b = len(batch)
        masks = (torch.rand(b, n_subsets, 28 * 28, generator=gen) < fraction).float()
        removed_attr = (masks * attr.reshape(b, 1, -1)).sum(-1)

        perturbed = batch.unsqueeze(1) * (1 - masks.view(b, n_subsets, 1, 28, 28))
        with torch.no_grad():
            out = model(perturbed.reshape(-1, 3, 28, 28).to(device)).cpu()
        out = out.view(b, n_subsets, -1)
        after = out.gather(2, cls.view(b, 1, 1).expand(b, n_subsets, 1)).squeeze(-1)
        drop = base[:, None] - after

        a = removed_attr - removed_attr.mean(1, keepdim=True)
        d = drop - drop.mean(1, keepdim=True)
        corrs.append((a * d).sum(1) / (a.norm(dim=1) * d.norm(dim=1) + 1e-12))
    return torch.cat(corrs).mean().item()


def color_flip_consistency(model, images, device):
    """Fraction of predictions that stay the same when the ink color is swapped.

    A model that reads digit shape should be invariant to red <-> green; a model that
    relies on color will change its prediction.
    """
    gray = to_gray(images)
    colors = (images[:, 1].sum((1, 2)) > images[:, 0].sum((1, 2))).long()
    flipped = recolor(gray, 1 - colors)
    before = predict_logits(model, images, device).argmax(1)
    after = predict_logits(model, flipped, device).argmax(1)
    return (before == after).float().mean().item()