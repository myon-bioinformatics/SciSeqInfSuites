"""Closed-form single-generation Hardy-Weinberg natural selection reference."""

from ssislib.vacuum_validation import _finite


def hardy_weinberg_selection_step(
    p: float = 0.1,
    *,
    w_aa: float = 1.0,
    w_ab: float = 1.0,
    w_bb: float = 0.8,
) -> dict[str, float]:
    """Return mean fitness, next-generation allele frequency p', delta_p, and heterozygosity."""
    p_val = _finite(p, "p", nonnegative=True)
    if p_val > 1.0:
        raise ValueError("p must be <= 1")
    waa = _finite(w_aa, "w_aa", nonnegative=True)
    wab = _finite(w_ab, "w_ab", nonnegative=True)
    wbb = _finite(w_bb, "w_bb", nonnegative=True)

    q_val = 1.0 - p_val
    w_bar = p_val * p_val * waa + 2.0 * p_val * q_val * wab + q_val * q_val * wbb
    if w_bar <= 0.0:
        raise ValueError("mean fitness must be > 0")

    p_next = (p_val * p_val * waa + p_val * q_val * wab) / w_bar
    delta_p = (p_val * q_val * (p_val * (waa - wab) + q_val * (wab - wbb))) / w_bar
    return {
        "mean_fitness": w_bar,
        "p_next": p_next,
        "delta_p": delta_p,
        "heterozygosity": 2.0 * p_val * q_val,
    }
