"""Waveform comparison and perturbation metrics for 1D signals (stdlib only).

Supports comparing a reference 1D waveform against an observed waveform
(such as electronic-tongue voltammograms or proximity/baseline wave
perturbations) by reusing ``ssislib.signal`` validation and energy helpers.
Threshold decisions (epsilon gating) remain with the caller.
"""

from __future__ import annotations

import math
from typing import Iterable

from ssislib.signal import _require_real_sequence, _silence_intervals, rms_amplitude, signal_energy
from ssislib.simulation_inputs import validate_positive_int


def _aligned_residual(reference, observed):
    ref = _require_real_sequence(reference, "reference")
    obs = _require_real_sequence(observed, "observed")
    if not ref:
        raise ValueError("waveforms must not be empty")
    if len(ref) != len(obs):
        raise ValueError("reference and observed must have the same length")
    diff = [o - r for r, o in zip(ref, obs)]
    if not all(math.isfinite(d) for d in diff):
        raise ValueError("waveform residual must be finite")
    return ref, obs, diff


def waveform_anomalies(
    observed: Iterable[float],
    *,
    reference: Iterable[float] | None = None,
    tolerance: float = 0.0,
    min_samples: int = 1,
) -> dict:
    """Localize contiguous residual excursions strictly above caller tolerance.

    A missing reference means an explicit zero baseline. Return signed
    residuals, individual excursion indices and half-open anomaly spans
    of at least min_samples consecutive excursions. No smoothing or
    interpolation; missing/nonfinite samples are rejected rather than
    represented as zero. This is generic numeric inspection, not medical
    diagnosis or evidence that the source data was faithfully encoded.
    """
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite nonnegative number")
    min_samples = validate_positive_int(min_samples, "min_samples")
    if reference is None:
        diff = _require_real_sequence(observed, "observed")
        if not diff:
            raise ValueError("waveforms must not be empty")
    else:
        _, _, diff = _aligned_residual(reference, observed)
    excursions = [abs(value) > tolerance for value in diff]
    # The existing boolean-run grouping used by silence detection is
    # independent of amplitude semantics; reuse it for residual excursions.
    spans = _silence_intervals(excursions, min_samples)
    return {
        "residual_wave": diff,
        "excursion_indices": [i for i, flag in enumerate(excursions) if flag],
        "anomaly_spans": spans,
        "anomaly_detected": bool(spans),
        "tolerance": float(tolerance),
        "min_samples": min_samples,
    }


def compare_waveforms(
    reference: Iterable[float],
    observed: Iterable[float],
) -> dict[str, float | int | None]:
    """Compare ``reference`` and ``observed`` 1D finite-real sequences."""
    ref, obs, diff = _aligned_residual(reference, observed)
    ref_energy = signal_energy([ref])
    obs_energy = signal_energy([obs])
    diff_energy = signal_energy([diff])

    l2_distance = math.sqrt(diff_energy)
    rmse = rms_amplitude([diff])
    max_abs_diff = max(abs(d) for d in diff)

    rel_energy_change = None if ref_energy == 0.0 else diff_energy / ref_energy
    denom = math.sqrt(ref_energy * obs_energy)
    cosine_similarity = 0.0 if denom == 0.0 else sum(r * o for r, o in zip(ref, obs)) / denom

    ref_peak_idx = max(range(len(ref)), key=lambda i: abs(ref[i]))
    obs_peak_idx = max(range(len(obs)), key=lambda i: abs(obs[i]))

    return {
        "l2_distance": l2_distance,
        "rmse": rmse,
        "max_abs_diff": max_abs_diff,
        "relative_energy_change": rel_energy_change,
        "cosine_similarity": cosine_similarity,
        "peak_shift": obs_peak_idx - ref_peak_idx,
    }
