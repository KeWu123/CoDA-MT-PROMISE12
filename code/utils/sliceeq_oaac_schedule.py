"""Learning-rate schedule used by the converged OAAC experiment."""

import math


def cosine_learning_rate(base_lr, iteration, max_iterations):
    """Return step-wise cosine learning rate without extra hyperparameters."""
    if base_lr <= 0.0:
        raise ValueError('base_lr must be positive')
    if max_iterations < 1:
        raise ValueError('max_iterations must be positive')
    if iteration < 0:
        raise ValueError('iteration must be nonnegative')
    progress = min(float(iteration) / float(max_iterations), 1.0)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
