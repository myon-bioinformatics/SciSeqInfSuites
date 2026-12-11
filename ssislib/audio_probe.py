"""Audio-output probe oracle reusing ssislib.signal primitives (stdlib only).

Verifies whether a 1D audio sample sequence is non-silent and (optionally)
matches an expected fundamental frequency within tolerance, returning digital
pass/fail booleans alongside measured metrics.
"""

from __future__ import annotations

import math
from typing import Iterable

from ssislib.signal import (
    _require_rate,
    _require_real_sequence,
    detect_silence,
    fundamental_frequency,
    rms_dbfs,
)


def verify_audio_probe(
    samples: Iterable[float],
    *,
    rate: int = 44100,
    expected_hz: float | None = None,
    hz_tol: float = 5.0,
    silence_threshold_dbfs: float = -40.0,
) -> dict[str, object]:
    """Verify non-silence and optional target pitch of a 1D audio waveform."""
    seq = _require_real_sequence(samples, "samples")
    if not seq:
        raise ValueError("samples must not be empty")
    sr = _require_rate(rate)
    if expected_hz is not None:
        if type(expected_hz) not in (int, float) or not math.isfinite(float(expected_hz)) or float(expected_hz) <= 0.0:
            raise ValueError("expected_hz must be a finite positive number")
    if type(hz_tol) not in (int, float) or not math.isfinite(float(hz_tol)) or float(hz_tol) <= 0.0:
        raise ValueError("hz_tol must be a finite positive number")
    if type(silence_threshold_dbfs) not in (int, float) or not math.isfinite(float(silence_threshold_dbfs)):
        raise ValueError("silence_threshold_dbfs must be a finite number")

    dbfs = rms_dbfs([seq])
    not_silent = dbfs is not None and dbfs > float(silence_threshold_dbfs)
    silence_spans = detect_silence([seq], rate=sr, threshold=float(silence_threshold_dbfs), min_duration=min(0.05, len(seq) / sr * 0.5))

    measured_hz: float | None = None
    pitch_ok: bool | None = None
    if not_silent:
        measured_hz = fundamental_frequency([seq], rate=sr)
        if expected_hz is not None:
            pitch_ok = measured_hz is not None and abs(measured_hz - float(expected_hz)) <= float(hz_tol)
    elif expected_hz is not None:
        pitch_ok = False

    ok = not_silent and (pitch_ok if pitch_ok is not None else True)
    return {
        "ok": ok,
        "not_silent": not_silent,
        "rms_dbfs": dbfs,
        "measured_hz": measured_hz,
        "pitch_ok": pitch_ok,
        "silence_spans": silence_spans,
    }
