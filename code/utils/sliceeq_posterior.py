"""Posterior-preserving occupancy for SliceEq re-acquisition."""

import torch


def lcc_projected_posterior(logits, lcc_mask):
    """Project teacher confidence onto the inherited LCC pseudo topology."""
    if logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError('logits must have shape [B,2,H,W]')
    if lcc_mask.shape != logits.shape[:1] + logits.shape[2:]:
        raise ValueError('lcc_mask must have shape [B,H,W]')
    probabilities = torch.softmax(logits, dim=1)
    confidence = probabilities.max(dim=1).values
    foreground = torch.where(
        lcc_mask > 0, confidence, 1.0 - confidence)
    posterior = torch.stack((1.0 - foreground, foreground), dim=1)
    if not torch.isfinite(posterior).all():
        raise FloatingPointError('teacher posterior contains non-finite values')
    return posterior.detach()


def profile_weighted_posterior(posterior_stack, weights):
    """Integrate per-slice teacher posteriors with the sampled slice profile."""
    if posterior_stack.ndim != 5:
        raise ValueError('posterior_stack must have shape [B,K,C,H,W]')
    if weights.ndim != 2 or weights.shape != posterior_stack.shape[:2]:
        raise ValueError('weights must match posterior stack [B,K]')
    if not torch.isfinite(posterior_stack).all():
        raise FloatingPointError('posterior stack contains non-finite values')
    if (posterior_stack < 0).any() or (posterior_stack > 1).any():
        raise ValueError('posterior probabilities must lie in [0,1]')
    class_sums = posterior_stack.sum(dim=2)
    if not torch.allclose(
            class_sums, torch.ones_like(class_sums), atol=1e-6, rtol=1e-6):
        raise ValueError('posterior probabilities must sum to one')
    if (weights < 0).any() or not torch.allclose(
            weights.sum(dim=1), torch.ones(
                weights.shape[0], device=weights.device, dtype=weights.dtype),
            atol=1e-6, rtol=1e-6):
        raise ValueError('slice-profile weights must be normalized')
    occupancy = (
        posterior_stack * weights[:, :, None, None, None]).sum(dim=1)
    return occupancy.detach()


def posterior_softness(posterior):
    """Mean distance from the nearest hard binary target."""
    confidence = posterior.max(dim=1).values
    return (1.0 - confidence).mean().detach()