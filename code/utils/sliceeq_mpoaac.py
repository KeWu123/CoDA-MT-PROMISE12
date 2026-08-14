"""Moment-preserving monotonic appearance transform for SliceEqOcc."""

import torch


LOG_GAMMA_RANGE = (-0.20, 0.20)


def _uniform_per_sample(images, value_range, generator):
    low, high = value_range
    if high < low:
        raise ValueError('appearance range must be ordered')
    values = torch.rand(
        (images.shape[0], 1, 1, 1), dtype=images.dtype,
        device=images.device, generator=generator)
    return low + (high - low) * values


def _population_std(images, mean):
    return ((images - mean).square().mean(
        dim=(1, 2, 3), keepdim=True)).sqrt()


@torch.no_grad()
def moment_preserving_appearance_transform(
        images, generator=None, epsilon=1e-6):
    """Warp histogram shape while preserving per-sample mean and variance.

    A positive gamma warp changes MRI appearance without changing coordinates.
    A positive affine restoration then exactly matches the source first two
    moments up to floating-point error. The full mapping remains monotonic, so
    the paired fractional-occupancy target is still valid.
    """
    if images.ndim != 4:
        raise ValueError('MP-OAAC images must have shape [B,C,H,W]')
    if images.shape[0] < 1 or images.shape[1] < 1 or \
            images.shape[-2] < 2 or images.shape[-1] < 2:
        raise ValueError('MP-OAAC requires a nonempty spatial image batch')
    if not images.is_floating_point():
        raise TypeError('MP-OAAC images must be floating point')
    if not torch.isfinite(images).all():
        raise FloatingPointError('MP-OAAC images contain non-finite values')
    if epsilon <= 0.0:
        raise ValueError('epsilon must be positive')

    flattened = images.flatten(1)
    minimum = flattened.min(dim=1).values.view(-1, 1, 1, 1)
    maximum = flattened.max(dim=1).values.view(-1, 1, 1, 1)
    span = maximum - minimum
    source_mean = images.mean(dim=(1, 2, 3), keepdim=True)
    source_std = _population_std(images, source_mean)
    valid = torch.logical_and(span > epsilon, source_std > epsilon)

    safe_span = torch.where(valid, span, torch.ones_like(span))
    normalized = (images - minimum) / safe_span
    log_gamma = _uniform_per_sample(
        images, LOG_GAMMA_RANGE, generator)
    gamma_warped = normalized.pow(torch.exp(log_gamma))

    warped_mean = gamma_warped.mean(dim=(1, 2, 3), keepdim=True)
    warped_std = _population_std(gamma_warped, warped_mean)
    safe_warped_std = torch.where(
        warped_std > epsilon, warped_std, torch.ones_like(warped_std))
    transformed = source_mean + source_std * (
        gamma_warped - warped_mean) / safe_warped_std
    transformed = torch.where(valid, transformed, images)

    if not torch.isfinite(transformed).all():
        raise FloatingPointError('MP-OAAC produced non-finite values')

    transformed_mean = transformed.mean(dim=(1, 2, 3), keepdim=True)
    transformed_std = _population_std(transformed, transformed_mean)
    normalized_change = (
        (transformed - images).abs().flatten(1).mean(dim=1) /
        safe_span.flatten())
    metadata = {
        'appearance_abs_log_gamma_mean': log_gamma.abs().mean(),
        'appearance_abs_log_contrast_mean': images.new_zeros(()),
        'appearance_abs_brightness_fraction_mean': images.new_zeros(()),
        'appearance_normalized_absolute_change': normalized_change.mean(),
        'appearance_active_sample_fraction': (
            normalized_change > 1e-7).to(images.dtype).mean(),
        'appearance_below_source_min_fraction': (
            transformed < minimum).to(images.dtype).mean(),
        'appearance_above_source_max_fraction': (
            transformed > maximum).to(images.dtype).mean(),
        'appearance_mean_absolute_error': (
            transformed_mean - source_mean).abs().mean(),
        'appearance_std_absolute_error': (
            transformed_std - source_std).abs().mean(),
    }
    return transformed.detach(), metadata
