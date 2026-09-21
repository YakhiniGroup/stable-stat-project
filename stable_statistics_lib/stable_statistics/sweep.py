"""Summarize a finite sweep without assuming monotone Monte Carlo estimates."""
import numpy as np


def largest_satisfying_rate(rates, satisfies):
    """Largest tested rate satisfying an inclusive criterion, or None if empty.

    This does not imply that every smaller rate satisfies the criterion.
    """
    rates = np.asarray(rates, dtype=float)
    satisfies = np.asarray(satisfies, dtype=bool)
    if rates.ndim != 1 or rates.shape != satisfies.shape:
        raise ValueError("rates and satisfies must be aligned one-dimensional arrays")
    selected = rates[satisfies]
    return float(selected.max()) if selected.size else None
