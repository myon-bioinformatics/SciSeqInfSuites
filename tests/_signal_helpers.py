"""Shared stdlib-only waveform fixtures for signal unit tests."""
from __future__ import annotations

import math

RATE = 8000


def sine(nframes, *, rate=RATE, freq=250, amp=0.5, channels=1, phase=0.0):
    out = []
    for _ in range(channels):
        out.append([
            amp * math.sin(2 * math.pi * freq * index / rate + phase)
            for index in range(nframes)
        ])
    return out


def impulse(nframes, *, at=0, amp=1.0, channels=1):
    out = [[0.0] * nframes for _ in range(channels)]
    for channel in out:
        channel[at] = amp
    return out


def silence(nframes, *, channels=1):
    return [[0.0] * nframes for _ in range(channels)]
