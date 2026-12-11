"""Tactile-to-wave and thermal-perception transducer reference (stdlib only).

Maps tactile surface properties—roughness/sharpness (0..1) and surface
temperature (°C)—to a deterministic sinusoidal superposition via
``ssislib.wave.sample_wave`` and a signed thermal gradient relative to skin
temperature. Does not run time-stepping heat conduction.
"""

from ssislib.vacuum_validation import _finite
from ssislib.wave import sample_wave


def transduce_touch(
    *,
    roughness=0.0,
    temperature_c=20.0,
    skin_temp_c=36.5,
    base_hz=220.0,
    sample_rate_hz=8000,
    samples=160,
):
    """Convert tactile roughness and temperature into wave components and thermal sensation."""
    rough = _finite(roughness, "roughness", nonnegative=True)
    if rough > 1.0:
        raise ValueError("roughness must be in [0, 1]")
    temp = _finite(temperature_c, "temperature_c")
    skin = _finite(skin_temp_c, "skin_temp_c")
    if temp < -273.15 or skin < -273.15:
        raise ValueError("temperature must be above absolute zero")
    f0 = _finite(base_hz, "base_hz", positive=True)

    # Roughness adds higher odd harmonics (sharp/prickly waveform) while keeping
    # fundamental amplitude bounded; roughness=0 yields a pure smooth sine wave.
    components = [{"frequency_hz": f0, "amplitude": 1.0, "phase_rad": 0.0}]
    if rough > 0.0:
        for k in (3, 5, 7):
            freq = f0 * k
            if freq < 0.5 * sample_rate_hz:
                components.append({
                    "frequency_hz": freq,
                    "amplitude": rough / k,
                    "phase_rad": 0.0,
                })

    wave = sample_wave(components, sample_rate_hz=sample_rate_hz, samples=samples)
    delta_t = temp - skin
    if delta_t <= -5.0:
        thermal_sensation = "cold"
    elif delta_t >= 5.0:
        thermal_sensation = "hot"
    else:
        thermal_sensation = "neutral"

    return {
        "roughness": rough,
        "temperature_c": temp,
        "skin_temp_c": skin,
        "delta_temp_c": delta_t,
        "thermal_sensation": thermal_sensation,
        "wave": wave,
    }
