"""Independent thin-lens imaging closed-form reference (stdlib only).

SI units: metre (m).

The lensmaker equation stays in ``lensmaker_reference``. Spherical-mirror
imaging stays in ``spherical_mirror_reference``. The exam solver
``thin_lens_optics`` calls this module.

Sign conventions
----------------
- Object distance ``a > 0``.
- Focal length ``f`` is nonzero. Positive ``f`` is converging.
- Image distance satisfies ``1/b = 1/f − 1/a``.
- Magnification is ``−b / a``.
- A positive image distance is a real image on the far side of the lens.
- An object at the focal point is rejected because the image is at infinity.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = ("thin_lens_image",)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def thin_lens_image(object_dist_m: float, focal_length_m: float) -> dict[str, float]:
    """Return image distance, magnification, and a real-image flag."""
    object_distance = _finite(object_dist_m, "object_dist_m", positive=True)
    focal = _finite(focal_length_m, "focal_length_m")
    if focal == 0.0:
        raise ValueError("focal_length_m must be non-zero")
    inverse_image = 1.0 / focal - 1.0 / object_distance
    if abs(inverse_image) < 1e-15:
        raise ValueError("object at focal point produces image at infinity")
    image = 1.0 / inverse_image
    return {
        "image_dist_m": _finite_result(image, "image_dist_m"),
        "magnification": _finite_result(-image / object_distance, "magnification"),
        "is_real_image": 1.0 if image > 0.0 else 0.0,
    }
