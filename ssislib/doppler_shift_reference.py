"""Closed-form acoustic Doppler shift reference for moving source and observer."""

from ssislib.vacuum_validation import _finite


def doppler_observed_frequency(
    *,
    source_freq_hz: float = 440.0,
    sound_speed_mps: float = 340.0,
    v_observer_mps: float = 10.0,
    v_source_mps: float = 20.0,
) -> dict[str, float]:
    """Return observed approaching & receding frequencies and beat frequency."""
    f0 = _finite(source_freq_hz, "source_freq_hz", positive=True)
    cs = _finite(sound_speed_mps, "sound_speed_mps", positive=True)
    vo = _finite(v_observer_mps, "v_observer_mps")
    vs = _finite(v_source_mps, "v_source_mps")

    if abs(vs) >= cs:
        raise ValueError("|v_source_mps| must be < sound_speed_mps")
    if abs(vo) >= cs:
        raise ValueError("|v_observer_mps| must be < sound_speed_mps")

    f_approach = f0 * ((cs + vo) / (cs - vs))
    f_recede = f0 * ((cs - vo) / (cs + vs))
    beat_freq = abs(f_approach - f_recede)

    return {
        "f_approach_hz": f_approach,
        "f_recede_hz": f_recede,
        "beat_freq_hz": beat_freq,
    }
