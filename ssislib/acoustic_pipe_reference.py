"""Closed-form acoustic pipe resonance reference with end correction."""

from ssislib.vacuum_validation import _finite


def acoustic_pipe_harmonics(
    *,
    length_m: float = 0.5,
    radius_m: float = 0.02,
    sound_speed_mps: float = 340.0,
    open_ends: int = 2,
    max_mode: int = 3,
) -> dict[str, float | list[float]]:
    """Return effective acoustic length and resonant harmonic frequencies (Hz)."""
    length = _finite(length_m, "length_m", positive=True)
    rad = _finite(radius_m, "radius_m", nonnegative=True)
    cs = _finite(sound_speed_mps, "sound_speed_mps", positive=True)
    if isinstance(open_ends, bool) or open_ends not in (1, 2):
        raise ValueError("open_ends must be 1 (closed-open) or 2 (open-open)")
    if isinstance(max_mode, bool) or not isinstance(max_mode, int) or max_mode <= 0:
        raise ValueError("max_mode must be a positive integer")

    l_eff = length + open_ends * 0.6 * rad
    freqs: list[float] = []
    if open_ends == 2:
        for n in range(1, max_mode + 1):
            freqs.append((n * cs) / (2.0 * l_eff))
    else:
        for n in range(1, max_mode + 1):
            freqs.append(((2 * n - 1) * cs) / (4.0 * l_eff))

    return {
        "effective_length_m": l_eff,
        "fundamental_hz": freqs[0],
        "frequencies_hz": freqs,
    }
