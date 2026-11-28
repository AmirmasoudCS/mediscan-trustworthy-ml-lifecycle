"""Training loop supporting bias-aware sampling, color jitter, and Group DRO."""

import json
import random
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from mediscan import config as C
from mediscan.data.io import load_prepared
from mediscan.evaluation import metrics as M
from mediscan.models.cnn import ColorBlind, MediScanCNN
from mediscan.models.group_dro import GroupDRO
from mediscan.pipeline.augmentations import random_recolor
from mediscan.training.configs import TrainConfig, describe_methods

NUM_GROUPS = 20
TEST_SPLITS = ("test_id", "test_ood1", "test_ood2")


def get_device():
    """Return the GPU if available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg):
    """Create the CNN described by a configuration (optionally color-blind)."""
    net = MediScanCNN(use_batch_norm=True)
    return ColorBlind(net) if cfg.grayscale else net


@torch.no_grad()
def predict_logits(model, images, device, batch_size=1000):
    """Run the model over a tensor of images and return logits on the CPU."""
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        out.append(model(images[i:i + batch_size].to(device)).cpu())
    return torch.cat(out)


def make_train_loader(data, cfg):
    """Build the training DataLoader, with weighted sampling if configured."""
    dataset = TensorDataset(data["images"], data["labels"], data["colors"], data["groups"])
    if cfg.weighted_sampling:
        sampler = WeightedRandomSampler(data["weights"], num_samples=len(dataset),
                                        replacement=True)
        return DataLoader(dataset, batch_size=cfg.batch_size, sampler=sampler,
                          drop_last=True)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True)


def save_checkpoint(model, cfg, best_epoch, train_seconds):
    """Save weights and metadata to artifacts/model_<name>.pth."""
    path = C.ARTIFACTS_DIR / f"model_{cfg.name}.pth"
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": asdict(cfg),
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
    }, path)
    return path


def load_model(name, device="cpu"):
    """Load a trained model by name.

    Returns:
        Tuple (model in eval mode, TrainConfig, raw checkpoint dict).
    """
    ckpt = torch.load(C.ARTIFACTS_DIR / f"model_{name}.pth", map_location=device)
    cfg = TrainConfig(**ckpt["config"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg, ckpt


def train(cfg, flow=None):
    """Train one model and save its checkpoint and training history.

    The best epoch is chosen on the validation split only (average accuracy or
    worst-group accuracy, depending on cfg.select_by); test sets are evaluated once
    at the end.

    Args:
        cfg: A TrainConfig.
        flow: Optional FactFlow logger.

    Returns:
        Dict with the training summary.
    """
    set_seed(cfg.seed)
    device = get_device()
    prepared = load_prepared(cfg.data_version)
    train_data, val = prepared["train"], prepared["val"]
    print(f"== {cfg.name} on {device} (data {cfg.data_version}) ==")

    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                 weight_decay=cfg.weight_decay)
    dro = GroupDRO(NUM_GROUPS, cfg.dro_eta, device) if cfg.group_dro else None
    loader = make_train_loader(train_data, cfg)

    best_score, best_state, best_epoch, history = -1.0, None, 0, []
    start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, steps = 0.0, 0
        for images, labels, colors, groups in loader:
            if cfg.color_jitter_p > 0:
                images, colors = random_recolor(images, colors, cfg.color_jitter_p)
                groups = labels * 2 + colors
            images, labels, groups = images.to(device), labels.to(device), groups.to(device)

            losses = F.cross_entropy(model(images), labels, reduction="none")
            loss = dro.loss(losses, groups) if dro is not None else losses.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            steps += 1

        preds = predict_logits(model, val["images"], device).argmax(1)
        val_acc = (preds == val["labels"]).float().mean().item()
        val_worst = M.worst_group_accuracy(preds, val["labels"], val["groups"], NUM_GROUPS)
        score = val_acc if cfg.select_by == "avg" else val_worst
        history.append({"epoch": epoch, "train_loss": total / steps,
                        "val_acc": val_acc, "val_worst_group_acc": val_worst})
        print(f"epoch {epoch:02d} | loss {total / steps:.4f} | val acc {val_acc:.4f} "
              f"| val worst-group {val_worst:.4f}")
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = round(time.time() - start, 1)
    model.load_state_dict(best_state)
    test = {}
    for split in TEST_SPLITS:
        logits = predict_logits(model, prepared[split]["images"], device)
        test[split] = M.accuracy(logits, prepared[split]["labels"])
    print(f"best epoch {best_epoch} | time {train_seconds}s | test {test}")

    save_checkpoint(model, cfg, best_epoch, train_seconds)
    summary = {"config": asdict(cfg), "methods": describe_methods(cfg),
               "best_epoch": best_epoch, "train_seconds": train_seconds,
               "test_acc": test, "history": history}
    (C.ARTIFACTS_DIR / f"train_{cfg.name}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    if flow is not None:
        flow.log_fact("modeling", "mitigation_applied", {
            "model": cfg.name, **describe_methods(cfg)})
        flow.log_fact("modeling", "model_trained", {
            "model": cfg.name, "data_version": cfg.data_version,
            "best_epoch": best_epoch, "train_seconds": train_seconds,
            "select_by": cfg.select_by, "test_acc": test})
    return summary