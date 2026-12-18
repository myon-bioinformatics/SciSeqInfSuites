"""Music-network scientific bindings: wave Probe and Assignment→Plan resolve.

Implements the *signal* side of Aoi ``research/music-network`` concepts
(Probe, Assignment, Plan). Ontology / Lease / Route identities stay in Aoi.
Does not own Tone playback, MusicXML bytes, or studio UI.

Reuses:
  - ``ssislib.wave.sample_wave`` for known probe stimuli
  - ``ssislib.audio_probe.verify_audio_probe`` for non-silence / pitch
  - ``ssislib.waveform_compare.compare_waveforms`` for residual match
  - ``ssislib.signal`` MIDI range conventions shared with ``note_plan``
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from ssislib.audio_probe import verify_audio_probe
from ssislib.wave import sample_wave
from ssislib.waveform_compare import compare_waveforms

_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_MAX_EVENTS = 256
_MAX_ASSIGNMENTS = 1024
_MAX_US = 3_600_000_000  # one hour in microseconds


def midi_note_name(midi: int) -> str:
    """Sharp spelling of MIDI 0..127 (``60`` → ``C4``), matching ``note_plan``."""
    if type(midi) is not int or not 0 <= midi <= 127:
        raise ValueError("midi must be an integer from 0 to 127")
    return _NAMES[midi % 12] + str(midi // 12 - 1)


def probe_link(
    observed: Iterable[float],
    *,
    reference: Iterable[float] | None = None,
    components: Sequence[Mapping[str, float]] | None = None,
    sample_rate_hz: int | float = 8000,
    samples: int | None = None,
    expected_hz: float | None = None,
    hz_tol: float = 5.0,
    silence_threshold_dbfs: float = -40.0,
    max_rmse: float = 0.05,
    min_cosine: float = 0.95,
) -> dict[str, Any]:
    """Decide whether an observed wave shows a linked endpoint (Probe).

    Provide either ``reference`` samples or ``components`` (passed to
    ``sample_wave``). Connectivity requires:
      1. ``verify_audio_probe`` passes (not silent; optional pitch match)
      2. ``compare_waveforms`` RMSE ≤ ``max_rmse`` and cosine ≥ ``min_cosine``

    Existing instruments are not displaced: this only reports link health.
    """
    if (reference is None) == (components is None):
        raise ValueError("provide exactly one of reference or components")
    if type(max_rmse) not in (int, float) or not math.isfinite(float(max_rmse)) or float(max_rmse) < 0:
        raise ValueError("max_rmse must be a finite nonnegative number")
    if type(min_cosine) not in (int, float) or not math.isfinite(float(min_cosine)) or not -1.0 <= float(min_cosine) <= 1.0:
        raise ValueError("min_cosine must be a finite number in [-1, 1]")

    obs = list(observed)
    if type(sample_rate_hz) not in (int, float) or not math.isfinite(float(sample_rate_hz)):
        raise ValueError("sample_rate_hz must be a finite number")
    rate_f = float(sample_rate_hz)
    if rate_f <= 0 or not rate_f.is_integer():
        raise ValueError("sample_rate_hz must be a positive integer value")
    rate = int(rate_f)

    if reference is not None:
        ref = list(reference)
    else:
        if samples is None:
            samples = len(obs)
        if type(samples) is not int or samples < 1:
            raise ValueError("samples must be a positive integer")
        if len(obs) != samples:
            raise ValueError("observed length must equal samples when components are given")
        wave = sample_wave(components, sample_rate_hz=rate, samples=samples)
        ref = list(wave["values"])

    audio = verify_audio_probe(
        obs,
        rate=rate,
        expected_hz=expected_hz,
        hz_tol=hz_tol,
        silence_threshold_dbfs=silence_threshold_dbfs,
    )
    compare = compare_waveforms(ref, obs)
    match = (
        float(compare["rmse"]) <= float(max_rmse)
        and float(compare["cosine_similarity"]) >= float(min_cosine)
    )
    connected = bool(audio["ok"]) and match
    return {
        "schema": "ssis-music-probe/1",
        "connected": connected,
        "match": match,
        "audio_probe": audio,
        "compare": compare,
        "sample_rate_hz": rate,
        "sample_count": len(obs),
    }


def resolve_assignment_plan(
    assignments: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Resolve pad/button events through Assignment into ``note_plan``-shaped rows.

    Each assignment needs ``button`` (int) and ``midi`` (0..127); optional
    ``channel`` (0..15) and ``voice`` (str). Each event needs ``ref`` (button id),
    ``start_us`` and ``duration_us``; optional ``velocity`` in (0, 1].

    Returns ``[{note, midi, start_us, duration_us, ...}]`` sorted by start_us.
    Does not schedule audio; PSWB / Tone consume the plan.
    """
    if not isinstance(assignments, (list, tuple)) or not 1 <= len(assignments) <= _MAX_ASSIGNMENTS:
        raise ValueError(f"provide 1..{_MAX_ASSIGNMENTS} assignments")
    if not isinstance(events, (list, tuple)) or not 1 <= len(events) <= _MAX_EVENTS:
        raise ValueError(f"provide 1..{_MAX_EVENTS} events")

    mapping: dict[int, dict[str, Any]] = {}
    for row in assignments:
        if not isinstance(row, Mapping) or "button" not in row or "midi" not in row:
            raise ValueError("assignment needs button and midi")
        button = row["button"]
        midi = row["midi"]
        if type(button) is not int:
            raise ValueError("button must be an int")
        if type(midi) is not int or not 0 <= midi <= 127:
            raise ValueError("midi must be an integer from 0 to 127")
        if button in mapping:
            raise ValueError(f"duplicate button: {button}")
        channel = row.get("channel", 0)
        if type(channel) is not int or not 0 <= channel <= 15:
            raise ValueError("channel must be an integer from 0 to 15")
        voice = row.get("voice")
        if voice is not None and (not isinstance(voice, str) or not voice or len(voice) > 64):
            raise ValueError("voice must be short non-empty text when set")
        mapping[button] = {"midi": midi, "channel": channel, "voice": voice}

    plan: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, Mapping):
            raise ValueError("event must be a mapping")
        ref = event.get("ref", event.get("button"))
        if ref not in mapping:
            raise ValueError(f"unassigned ref: {ref}")
        start = event.get("start_us")
        duration = event.get("duration_us")
        if type(start) is not int or not 0 <= start < _MAX_US:
            raise ValueError("start_us must be an int in range")
        if type(duration) is not int or not 1 <= duration <= _MAX_US - start:
            raise ValueError("duration_us must be a positive int within bounds")
        velocity = event.get("velocity")
        if velocity is not None:
            if type(velocity) not in (int, float) or not math.isfinite(float(velocity)):
                raise ValueError("velocity must be finite")
            if not 0.0 < float(velocity) <= 1.0:
                raise ValueError("velocity must be in (0, 1]")
        assigned = mapping[ref]
        row_out: dict[str, Any] = {
            "note": midi_note_name(assigned["midi"]),
            "midi": assigned["midi"],
            "start_us": start,
            "duration_us": duration,
            "channel": assigned["channel"],
            "ref": ref,
        }
        if assigned["voice"] is not None:
            row_out["voice"] = assigned["voice"]
        if velocity is not None:
            row_out["velocity"] = float(velocity)
        plan.append(row_out)

    return sorted(plan, key=lambda row: (row["start_us"], row["ref"]))


def probe_tone_link(
    *,
    frequency_hz: float,
    observed: Iterable[float],
    sample_rate_hz: float = 8000,
    amplitude: float = 0.5,
    phase_rad: float = 0.0,
    hz_tol: float = 5.0,
    max_rmse: float = 0.08,
    min_cosine: float = 0.9,
) -> dict[str, Any]:
    """Convenience Probe: expected pure tone vs observed samples at the same length."""
    obs = list(observed)
    return probe_link(
        obs,
        components=[{"frequency_hz": frequency_hz, "amplitude": amplitude, "phase_rad": phase_rad}],
        sample_rate_hz=sample_rate_hz,
        samples=len(obs),
        expected_hz=frequency_hz,
        hz_tol=hz_tol,
        max_rmse=max_rmse,
        min_cosine=min_cosine,
    )


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _softshrink(x: float, lam: float) -> float:
    if x > lam:
        return x - lam
    if x < -lam:
        return x + lam
    return 0.0


def expression_from_sensor(
    *,
    dwell_s: float = 0.0,
    hit_count: int = 0,
    proximity: float = 0.0,
    approach: float = 0.0,
    shrink_lambda: float = 0.05,
) -> dict[str, Any]:
    """Map sensory-face-style pointer metrics to MIDI expression fields.

    Aligns with Aoi music-network Transfer propositions (σ→velocity, SoftShrink
    gate, unipolar pressure) without importing Aoi. Does not schedule notes.

    - dwell_s / hit_count → velocity in (0, 1] via σ
    - proximity in [0, 1] → aftertouch 0..127 and CC11 expression
    - approach (signed; positive nearer) → SoftShrink gate
    """
    for name, value in (("dwell_s", dwell_s), ("proximity", proximity), ("approach", approach),
                        ("shrink_lambda", shrink_lambda)):
        if type(value) not in (int, float) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if type(hit_count) is not int or hit_count < 0 or hit_count > 10_000:
        raise ValueError("hit_count must be an int from 0 to 10000")
    if float(dwell_s) < 0:
        raise ValueError("dwell_s must be nonnegative")
    if not 0.0 <= float(proximity) <= 1.0:
        raise ValueError("proximity must be in [0, 1]")
    if float(shrink_lambda) < 0:
        raise ValueError("shrink_lambda must be nonnegative")

    # σ mid at dwell≈0.5s or a few hits; matches Aoi M8 mid-point spirit.
    z = float(dwell_s) * 2.0 + float(hit_count) * 0.35 - 1.0
    velocity = max(1e-6, min(1.0, _sigmoid(z)))
    pressure = float(proximity) if float(proximity) > 0 else 0.0  # M13 unipolar
    aftertouch = int(round(pressure * 127))
    expression_cc = aftertouch  # CC11
    gate = _softshrink(float(approach), float(shrink_lambda)) != 0.0
    return {
        "schema": "ssis-music-expression/1",
        "velocity": velocity,
        "gate": gate,
        "aftertouch": aftertouch,
        "cc": {"11": expression_cc},
        "transfer": {"dwell_s": float(dwell_s), "hit_count": hit_count,
                     "proximity": float(proximity), "approach": float(approach)},
    }
