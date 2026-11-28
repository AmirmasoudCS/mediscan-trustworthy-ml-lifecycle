"""Group Distributionally Robust Optimization (Sagawa et al., 2020)."""

import torch


class GroupDRO:
    """Keeps a weight q per group that grows for groups with high loss.

    Each step the group weights are updated multiplicatively with the current group
    losses and the training loss is the q-weighted sum of group losses, so the model
    is pushed to improve its worst-performing groups.

    Attributes:
        q: Current group weights (sum to 1).
    """

    def __init__(self, num_groups, eta=0.01, device="cpu"):
        self.num_groups = num_groups
        self.eta = eta
        self.q = torch.ones(num_groups, device=device) / num_groups

    def loss(self, losses, groups):
        """Compute the robust loss for one mini-batch and update the group weights.

        Args:
            losses: Per-sample losses, shape (B,), with gradient.
            groups: Long tensor of group ids, shape (B,).

        Returns:
            Scalar robust loss. Groups absent from the batch contribute zero and keep
            their weight unchanged.
        """
        sums = torch.zeros(self.num_groups, device=losses.device).index_add(0, groups, losses)
        counts = torch.bincount(groups, minlength=self.num_groups).float()
        group_losses = sums / counts.clamp(min=1.0)

        self.q = self.q * torch.exp(self.eta * group_losses.detach())
        self.q = self.q / self.q.sum()
        return (self.q * group_losses).sum()