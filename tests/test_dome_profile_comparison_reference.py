"""Spherical vs conical dome profile comparison (github.io #1118, SSIS)."""

import math

import pytest

from ssislib.dome_profile_comparison_reference import dome_profile_comparison


def test_hemisphere_springing_matches_hand_values():
    # a = R = 10 m, q = 8000 N/m2, cone half-angle 45 degrees.
    result = dome_profile_comparison(
        springing_radius_m=10.0,
        springing_angle_rad=math.pi / 2,
        cone_half_angle_rad=math.pi / 4,
        surface_load_newtons_per_square_meter=8000.0,
        sample_count=25,
    )
    springing = result["springing"]
    assert result["sphere_radius_m"] == pytest.approx(10.0)
    assert result["tangent_matched"] is False
    # Sphere at the equator: N_phi = -qR, N_theta = +qR, ring tension 0.
    assert springing["spherical_n_phi_n_per_m"] == pytest.approx(-80_000.0)
    assert springing["spherical_n_theta_n_per_m"] == pytest.approx(80_000.0)
    assert springing["spherical_ring_tension_n"] == pytest.approx(0.0, abs=1e-6)
    # Cone: N_s = N_theta = -q*a at alpha = 45 degrees, T = q*a^2/sqrt(2).
    assert springing["conical_n_s_n_per_m"] == pytest.approx(-80_000.0)
    assert springing["conical_n_theta_n_per_m"] == pytest.approx(-80_000.0)
    assert springing["conical_ring_tension_n"] == pytest.approx(
        8000.0 * 100.0 / math.sqrt(2.0))
    assert springing["hoop_difference_n_per_m"] == pytest.approx(-160_000.0)
    assert result["spherical_hoop_tensile_at_springing"] is True
    assert result["conical_hoop_tensile_anywhere"] is False


def test_tangent_matched_default_and_sample_grid():
    result = dome_profile_comparison(springing_angle_rad=math.radians(60))
    assert result["tangent_matched"] is True
    assert result["cone_half_angle_rad"] == pytest.approx(math.radians(60))
    assert result["sphere_radius_m"] == pytest.approx(
        10.0 / math.sin(math.radians(60)))
    rows = result["samples"]
    assert len(rows) == 25
    assert rows[-1]["parallel_radius_m"] == pytest.approx(10.0)
    assert rows[-1]["spherical_phi_rad"] == pytest.approx(math.radians(60))
    # Self-weight hoop contrast along the whole profile.
    assert all(row["conical_n_theta_n_per_m"] < 0.0 for row in rows)
    assert rows[0]["spherical_n_theta_n_per_m"] < 0.0
    assert rows[-1]["spherical_n_theta_n_per_m"] > 0.0


def test_zero_load_is_zero_everywhere():
    result = dome_profile_comparison(
        surface_load_newtons_per_square_meter=0.0)
    assert all(
        row["spherical_n_theta_n_per_m"] == 0.0
        and row["conical_ring_tension_n"] == 0.0
        for row in result["samples"])
    assert result["spherical_hoop_tensile_at_springing"] is False


@pytest.mark.parametrize("kwargs", [
    {"springing_radius_m": 0.0},
    {"springing_angle_rad": 0.0},
    {"springing_angle_rad": math.pi},
    {"cone_half_angle_rad": math.pi / 2},
    {"surface_load_newtons_per_square_meter": -1.0},
    {"sample_count": 1},
    {"sample_count": 402},
])
def test_invalid_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        dome_profile_comparison(**kwargs)
