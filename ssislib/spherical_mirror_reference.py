"""Independent spherical-mirror Gaussian closed-form reference (stdlib only).

SI units: metre (m). Magnification is dimensionless.

Sign convention: real-is-positive Gaussian
------------------------------------------
- Object distance ``do > 0`` for a real object in front of the mirror.
- Focal length is positive for a concave mirror and negative for a convex
  mirror.
- Mirror equation: ``1/f = 1/do + 1/di``.
- Image distance ``di > 0`` is a real image on the object side of the mirror.
  ``di < 0`` is a virtual image behind the mirror.
- Magnification ``m = −di / do``. Negative ``m`` is an inverted real image
  for a real object and positive ``do``.
- The object at the focal point is rejected because the image is at infinity.

The frozen thin-lens exam function ``thin_lens_optics`` uses a different
geometric meaning of positive image distance: for a lens, positive image
distance is on the opposite side of the object. This module does not edit
that catalog entry. Algebraically both use a sum of reciprocal distances,
but the positive-``di`` side is not the same.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite

__all__ = (
    "spherical_mirror_image",
    "spherical_mirror_magnification",
)


def _finite_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def spherical_mirror_magnification(image_distance_m: float, object_distance_m: float) -> float:
    """Return magnification ``m = −di / do`` in the real-is-positive convention."""
    image = _finite(image_distance_m, "image_distance_m")
    obj = _finite(object_distance_m, "object_distance_m", positive=True)
    if image == 0.0:
        raise ValueError("image_distance_m must be nonzero")
    return _finite_result(-image / obj, "spherical_mirror_magnification")


def spherical_mirror_image(
    object_distance_m: float,
    focal_length_m: float,
) -> dict[str, float]:
    """Return image distance and magnification for a spherical mirror.

    Uses ``1/f = 1/do + 1/di`` with ``do > 0``. Concave ``f > 0``, convex
    ``f < 0``. Rejects ``do = f``.
    """
    obj = _finite(object_distance_m, "object_distance_m", positive=True)
    focal = _finite(focal_length_m, "focal_length_m")
    if focal == 0.0:
        raise ValueError("focal_length_m must be nonzero")
    if obj == focal:
        raise ValueError("object at the focal point produces an image at infinity")
    inverse_image = 1.0 / focal - 1.0 / obj
    if inverse_image == 0.0:
        raise ValueError("object at the focal point produces an image at infinity")
    image = _finite_result(1.0 / inverse_image, "image_distance_m")
    magnification = spherical_mirror_magnification(image, obj)
    return {
        "image_distance_m": image,
        "magnification": magnification,
        "object_distance_m": obj,
        "focal_length_m": focal,
    }
