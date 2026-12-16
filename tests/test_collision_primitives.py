"""Tests for N-D physically accurate bounce, TOI, and multi-bounce trajectory primitives."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

from ssislib import collision_primitives as cp, load_vendored
from ssislib.exam_science_catalog import elastic_head_on_collision
from ssislib.pendulum_wall_reference import string_post_impact_trajectory


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


class CollisionPrimitivesTests(unittest.TestCase):
    def test_reflect_vector_and_rigid_boundary_laws(self):
        # 1D, 2D, 3D, 4D reflections: involution at e=1, normal projection at e=0.
        cases = [
            ((3.0,), (-2.0,), (-3.0,)),
            ((3.0, -4.0), (0.0, 5.0), (3.0, 4.0)),
            ((1.0, -2.0, 3.0), (1.0, 1.0, 0.0), (2.0, -1.0, 3.0)),
            ((1.0, -1.0, 2.0, -4.0), (0.0, 0.0, 0.0, 1.0), (1.0, -1.0, 2.0, 4.0)),
        ]
        for vec, normal, expected in cases:
            reflected = cp.reflect_vector(vec, normal, restitution=1.0)
            for got, want in zip(reflected, expected, strict=True):
                self.assertAlmostEqual(got, want, places=14)
            twice = cp.reflect_vector(reflected, normal, restitution=1.0)
            for got, want in zip(twice, vec, strict=True):
                self.assertAlmostEqual(got, want, places=14)
            projected = cp.reflect_vector(vec, normal, restitution=0.0)
            self.assertAlmostEqual(_dot(projected, [x / math.hypot(*normal) for x in normal]), 0.0, places=14)

        # Unilateral non-collision when moving away from the boundary.
        no_hit = cp.collide_rigid_boundary((1.0, 2.0), (0.0, 1.0), restitution=0.5, mass=2.5)
        self.assertFalse(no_hit["collided"])
        self.assertEqual(no_hit["velocity_after"], (1.0, 2.0))
        self.assertEqual(no_hit["impulse"], (0.0, 0.0))
        self.assertEqual(no_hit["dissipated_energy"], 0.0)
        self.assertEqual(no_hit["external_work"], 0.0)
        self.assertEqual(no_hit["energy_balance_residual"], 0.0)

        # Moving-boundary Galilean work-energy balance: K' - K == J . v_b - dissipated.
        for e in (0.0, 0.45, 1.0):
            res = cp.collide_rigid_boundary(
                (2.0, -3.0, 1.5),
                (1.0, 2.0, -2.0),
                restitution=e,
                mass=3.0,
                boundary_velocity=(-0.5, 1.25, 0.75),
            )
            self.assertTrue(res["collided"])
            dk = res["kinetic_energy_after"] - res["kinetic_energy_before"]
            work = _dot(res["impulse"], (-0.5, 1.25, 0.75))
            self.assertAlmostEqual(dk, work - res["dissipated_energy"], places=12)
            self.assertEqual(res["boundary_velocity"], (-0.5, 1.25, 0.75))
            self.assertAlmostEqual(res["external_work"], work, places=12)
            self.assertAlmostEqual(res["energy_balance_residual"], 0.0, places=12)

        # Cancellation-free dissipated energy at grazing 1e-8 angle.
        grazing = cp.collide_rigid_boundary((1.0, -1e-8), (0.0, 1.0), restitution=0.5, mass=2.0)
        self.assertTrue(grazing["collided"])
        self.assertAlmostEqual(grazing["dissipated_energy"], 0.75e-16, places=28)

    def test_impulse_survives_extreme_mass_ratio_in_either_order(self):
        for a, b in ((1e200, 1e-200), (1e-200, 1e200)):
            hit = cp.collide_spheres((0.,), (1.,), a, (1.,), (0.,), b, restitution=0.)
            self.assertEqual(hit["impulse_magnitude"], 1e-200)
            self.assertEqual(hit["dissipated_energy"], 5e-201)

    def test_two_sphere_oblique_collision_laws(self):
        # Extreme mass ratio 1e12 : 1 conserves linear momentum.
        m1, m2 = 1e12, 1.0
        v1 = (2.0, -1.0, 0.5)
        v2 = (-3.0, -4.0, -1.5)
        res = cp.collide_spheres((0.0, 0.0, 0.0), v1, m1, (1.0, 1.0, 0.0), v2, m2, restitution=0.7)
        self.assertTrue(res["collided"])
        p_before = tuple(m1 * a + m2 * b for a, b in zip(v1, v2, strict=True))
        p_after = tuple(m1 * a + m2 * b for a, b in zip(res["vel1_after"], res["vel2_after"], strict=True))
        for got, want in zip(p_after, p_before, strict=True):
            self.assertTrue(math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-12))
        self.assertTrue(
            math.isclose(
                res["kinetic_energy_before"],
                res["kinetic_energy_after"] + res["dissipated_energy"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        )

        # Overflow safety for massive bodies (~1e200 kg).
        huge = cp.collide_spheres((0.0, 0.0), (2.0, 0.0), 1e200, (1.0, 0.0), (-1.0, 0.0), 2e200, restitution=1.0)
        self.assertTrue(all(math.isfinite(x) for x in huge["vel1_after"]))
        self.assertTrue(all(math.isfinite(x) for x in huge["vel2_after"]))
        self.assertEqual(huge["dissipated_energy"], 0.0)

        # Equal-mass e=1 oblique billiard collision produces orthogonal exit velocities (v1' . v2' == 0).
        for dims in (2, 3):
            pos1 = (0.0,) * dims
            pos2 = (1.0, 0.6) if dims == 2 else (1.0, 0.5, 0.4)
            oblique = cp.collide_spheres(pos1, (5.0, 0.0) + (0.0,) * (dims - 2), 1.5, pos2, (0.0,) * dims, 1.5, restitution=1.0)
            self.assertAlmostEqual(_dot(oblique["vel1_after"], oblique["vel2_after"]), 0.0, places=12)
            self.assertEqual(oblique["dissipated_energy"], 0.0)

        # Consistency with migrated SSIS reference models.
        for u1, u2, e in ((5.0, -2.0, 0.8), (-3.0, 4.0, 1.0), (2.0, 2.0, 0.5)):
            cat = elastic_head_on_collision(m1_kg=2.0, m2_kg=3.0, v1_mps=u1, v2_mps=u2, restitution=e)
            total = 5.0
            want_v1 = (2.0 * u1 + 3.0 * u2 - 3.0 * e * (u1 - u2)) / total
            want_v2 = (2.0 * u1 + 3.0 * u2 + 2.0 * e * (u1 - u2)) / total
            self.assertAlmostEqual(cat["v1_after_mps"], want_v1, places=14)
            self.assertAlmostEqual(cat["v2_after_mps"], want_v2, places=14)

        pend = string_post_impact_trajectory(1.5, 1.0, 0.4, 0.75)
        self.assertAlmostEqual(pend["vx_after"], -0.75 * pend["v0"] * math.cos(0.4), places=14)
        self.assertAlmostEqual(pend["vy_after"], pend["v0"] * math.sin(0.4), places=14)

    def test_continuous_toi_precision_far_field_and_near_surface(self):
        # 1e6 m far-field oblique sphere TOI preserves precision via Hearn-Baker + Citardauq.
        far = cp.toi_moving_spheres(
            (1e6, 0.1, 0.0), (-1.0, 0.0, 0.0), 0.1,
            (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.1,
        )
        self.assertIsNotNone(far)
        expected_t = 1e6 - math.sqrt(0.03)
        self.assertAlmostEqual(far["time"], expected_t, places=9)
        self.assertAlmostEqual(math.hypot(*far["center1"]), 0.2, places=10)

        far_plane = cp.toi_sphere_hyperplane((1e6 + 0.5, 2.0), (-1.0, 0.5), 0.5, (0.0, 0.0), (1.0, 0.0))
        self.assertIsNotNone(far_plane)
        self.assertAlmostEqual(far_plane["time"], 1e6, places=12)

        # Near-surface 1e-14 m TOI avoids quadratic cancellation.
        x_near = 1.0 + 1e-14
        near_spheres = cp.toi_moving_spheres(
            (x_near, 0.0), (-1.0, 0.0), 0.5,
            (0.0, 0.0), (0.0, 0.0), 0.5,
        )
        self.assertIsNotNone(near_spheres)
        self.assertAlmostEqual(near_spheres["time"], x_near - 1.0, places=26)

        y_near = 0.5 + 1e-14
        near_plane = cp.toi_sphere_hyperplane((y_near, 0.0), (-1.0, 0.0), 0.5, (0.0, 0.0), (1.0, 0.0))
        self.assertIsNotNone(near_plane)
        self.assertAlmostEqual(near_plane["time"], y_near - 0.5, places=26)

        # 2D & 3D segment capsule interior vs rounded endcap deflection.
        seg_interior = cp.toi_sphere_segment((2.0, 2.0, 0.0), (0.0, -2.0, 0.0), 0.5, (0.0, 0.0, 0.0), (4.0, 0.0, 0.0))
        self.assertIsNotNone(seg_interior)
        self.assertAlmostEqual(seg_interior["time"], 0.75, places=14)
        self.assertAlmostEqual(seg_interior["segment_parameter"], 0.5, places=14)
        self.assertEqual(seg_interior["normal"], (0.0, 1.0, 0.0))

        seg_cap = cp.toi_sphere_segment((0.0, 2.0), (0.0, -1.0), 0.5, (0.0, 0.0), (4.0, 0.0))
        self.assertIsNotNone(seg_cap)
        self.assertAlmostEqual(seg_cap["time"], 1.5, places=14)
        self.assertAlmostEqual(seg_cap["segment_parameter"], 0.0, places=14)

        # 2D zero-radius ray-segment intersection.
        ray = cp.toi_sphere_segment((1.0, 2.0), (1.0, -2.0), 0.0, (0.0, 0.0), (4.0, 0.0))
        self.assertIsNotNone(ray)
        self.assertAlmostEqual(ray["time"], 1.0, places=14)
        self.assertAlmostEqual(ray["segment_parameter"], 0.5, places=14)

    def test_multi_bounce_periodic_billiards_corners_cavity_and_pit(self):
        # 1. Finite-radius (1, 1) diamond periodic orbit in [0, 2] x [0, 2].
        walls_sq = cp.box_walls((0.0, 0.0), (2.0, 2.0))
        diamond = cp.trace_bounces((1.0, 0.2), (1.6, 1.6), walls_sq, radius=0.2, max_time=2.0)
        self.assertEqual(diamond["bounce_count"], 4)
        self.assertEqual(diamond["terminated_by"], "max_time")
        for got, want in zip(diamond["final_position"], (1.0, 0.2), strict=True):
            self.assertAlmostEqual(got, want, places=13)
        for got, want in zip(diamond["final_velocity"], (1.6, 1.6), strict=True):
            self.assertAlmostEqual(got, want, places=13)

        # 2. (2, 3) Lissajous periodic closed orbit in [0, 1.4] x [0, 1.4] with r=0.2 (effective 1x1 box).
        walls_liss = cp.box_walls((0.0, 0.0), (1.4, 1.4))
        liss = cp.trace_bounces((0.7, 0.2), (2.0, 3.0), walls_liss, radius=0.2, max_time=2.0)
        self.assertEqual(liss["bounce_count"], 10)
        self.assertEqual(liss["terminated_by"], "max_time")
        for got, want in zip(liss["final_position"], (0.7, 0.2), strict=True):
            self.assertAlmostEqual(got, want, places=12)
        for got, want in zip(liss["final_velocity"], (2.0, 3.0), strict=True):
            self.assertAlmostEqual(got, want, places=12)

        # 3. Simultaneous 90-degree corner bounce & e=0 inclined-wall slide without zero-time hang.
        corner = cp.trace_bounces((1.0, 1.0), (-1.0, -1.0), cp.box_walls((0.0, 0.0), (4.0, 4.0)), radius=0.25, max_bounces=2)
        self.assertEqual(corner["bounce_count"], 2)
        self.assertAlmostEqual(corner["elapsed_time"], 0.75, places=14)
        self.assertEqual(corner["final_velocity"], (1.0, 1.0))

        inclined = [{"kind": "hyperplane", "id": "ramp", "point": (0.0, 0.0), "normal": (1.0, 1.0), "restitution": 0.0}]
        slide = cp.trace_bounces((0.0, 2.0), (0.0, -2.0), inclined, radius=0.0, max_time=3.0)
        self.assertEqual(slide["bounce_count"], 1)
        self.assertEqual(slide["terminated_by"], "max_time")
        self.assertAlmostEqual(slide["final_velocity"][0], 1.0, places=14)
        self.assertAlmostEqual(slide["final_velocity"][1], -1.0, places=14)

        # 4. Spherical cavity circular billiard conserves angular momentum Lz across 40 bounces.
        cavity = [{"kind": "spherical_cavity", "id": "ring", "center": (0.0, 0.0), "radius": 2.0}]
        circ = cp.trace_bounces((0.6, 0.2), (1.1, 0.7), cavity, radius=0.1, max_bounces=40)
        self.assertEqual(circ["bounce_count"], 40)
        lz0 = 0.6 * 0.7 - 0.2 * 1.1
        for ev in circ["events"]:
            self.assertAlmostEqual(math.hypot(*ev["position"]), 1.9, places=12)
            px, py = ev["position"]
            vx, vy = ev["velocity_after"]
            self.assertAlmostEqual(px * vy - py * vx, lz0, places=11)

        # 5. Open-top box_walls escapes vertically; finite U-pit with bumper and brick escapes at angle.
        open_box = cp.box_walls((0.0, 0.0), (10.0, 10.0), open_faces=("+y",))
        self.assertEqual(len(open_box), 3)
        straight_out = cp.trace_bounces((5.0, 2.0), (0.0, -3.0), open_box, radius=0.2, restitution=0.85, max_bounces=8)
        self.assertEqual(straight_out["bounce_count"], 1)
        self.assertEqual(straight_out["terminated_by"], "escaped")
        self.assertAlmostEqual(straight_out["final_velocity"][1], 2.55, places=14)

        pit_obstacles = [
            *cp.polygon_segments([(0.0, 10.0), (0.0, 0.0), (10.0, 0.0), (10.0, 10.0)], closed=False, id_prefix="pit"),
            {"kind": "sphere", "id": "bumper", "center": (5.0, 5.0), "radius": 1.0},
            *cp.polygon_segments([[2.0, 7.0], [4.0, 7.0], [4.0, 8.0], [2.0, 8.0]], closed=True, segment_radius=0.1, id_prefix="brick"),
        ]
        pit = cp.trace_bounces((8.0, 2.0), (-2.0, 3.0), pit_obstacles, radius=0.2, restitution=0.85, max_bounces=32)
        self.assertEqual(pit["terminated_by"], "escaped")
        self.assertGreaterEqual(pit["bounce_count"], 2)
        self.assertGreater(pit["final_velocity"][1], 0.0)
        self.assertAlmostEqual(
            pit["initial_kinetic_energy"],
            pit["final_kinetic_energy"] + pit["total_dissipated_energy"],
            places=12,
        )

    def test_moving_obstacles_can_strike_a_stationary_body(self):
        for obstacle in (
            {"kind": "hyperplane", "point": (0,), "normal": (1,), "velocity": (1,)},
            {"kind": "sphere", "center": (-1,), "radius": 1, "velocity": (1,)},
        ):
            with self.subTest(kind=obstacle["kind"]):
                trace = cp.trace_bounces((1,), (0,), [obstacle], max_time=2)
                self.assertEqual(trace["waypoint_times"], [0, 1, 2])
                self.assertEqual(trace["final_velocity"], (2,))
                self.assertEqual(trace["final_position"], (3,))
                self.assertEqual(trace["total_path_length"], 2)
                away = cp.trace_bounces((1,), (0,), [dict(obstacle, velocity=(-1,))], max_time=2)
                self.assertEqual(away["terminated_by"], "stopped")
                self.assertEqual(away["bounce_count"], 0)
        # The body can also come to rest between impacts.
        walls = [
            {"kind": "hyperplane", "point": (0, 0), "normal": (1, 0), "restitution": 0},
            {"kind": "hyperplane", "point": (0, -2), "normal": (0, 1), "velocity": (0, 1)},
        ]
        restarted = cp.trace_bounces((1, 1), (-1, 0), walls, max_time=4)
        self.assertEqual(restarted["waypoint_times"], [0, 1, 3, 4])
        self.assertEqual(restarted["final_position"], (0, 3))

    def assert_energy_trace(self, trace, mass=1.0):
        # Independently recompute work from impulse and laboratory-frame
        # kinetic energy from actual emitted velocities, not residual fields.
        provider = load_vendored("ssis_pythdragoras", "vendor/pythdragoras.py")
        previous = trace["initial_kinetic_energy"]
        self.assertAlmostEqual(previous, 0.5 * mass * _dot(trace["initial_velocity"], trace["initial_velocity"]))
        works, losses, residuals = [], [], []
        for event in trace["events"]:
            before = 0.5 * mass * _dot(event["velocity_before"], event["velocity_before"])
            after = 0.5 * mass * _dot(event["velocity_after"], event["velocity_after"])
            work = _dot(event["impulse"], event["boundary_velocity"])
            loss = event["dissipated_energy"]
            residual = math.fsum((after, -before, -work, loss))
            self.assertAlmostEqual(before, previous, places=12)
            self.assertAlmostEqual(event["kinetic_energy_before"], before, places=12)
            self.assertAlmostEqual(event["kinetic_energy_after"], after, places=12)
            self.assertAlmostEqual(event["external_work"], work, places=12)
            self.assertGreaterEqual(loss, 0.0)
            self.assertAlmostEqual(event["energy_balance_residual"], residual, places=12)
            works.append(work)
            losses.append(loss)
            residuals.extend((residual, event["energy_balance_residual"]))
            previous = after
        final = 0.5 * mass * _dot(trace["final_velocity"], trace["final_velocity"])
        self.assertAlmostEqual(final, previous, places=12)
        self.assertAlmostEqual(trace["final_kinetic_energy"], final, places=12)
        self.assertAlmostEqual(trace["total_external_work"], math.fsum(works), places=12)
        self.assertAlmostEqual(trace["total_dissipated_energy"], math.fsum(losses), places=12)
        total_residual = math.fsum((final, -trace["initial_kinetic_energy"], -math.fsum(works), math.fsum(losses)))
        self.assertAlmostEqual(trace["energy_balance_residual"], total_residual, places=12)
        residuals.extend((total_residual, trace["energy_balance_residual"]))
        limit = 1e-12 * max(1.0, abs(final), abs(trace["initial_kinetic_energy"]),
                            math.fsum(abs(w) for w in works), math.fsum(losses))
        rules = [{"id": "collision-energy-balance", "unit": "J", "kind": "hard",
                  "source": "Delta K = impulse dot boundary_velocity - dissipation",
                  "lower": -limit, "upper": limit}]
        result = provider.range_screen([*residuals, -2 * limit, 2 * limit], rules, unit="J")
        self.assertEqual([row["status"] for row in result["candidates"]],
                         ["not_excluded"] * len(residuals) + ["rejected", "rejected"])

    def test_signed_boundary_work_and_energy_balance(self):
        # (initial velocity, wall velocity, restitution, work, loss, final K)
        for v, vb, e, w, d, k in (
            (-2, 0, 0.5, 0, 1.5, 0.5),
            (0, 1, 1, 2, 0, 2),
            (-3, -1, 1, -4, 0, 0.5),
            (0, 1, 0.5, 1.5, 0.375, 1.125),
            (0, 1, 0, 1, 0.5, 0.5),
        ):
            for kind in ("hyperplane", "sphere"):
                with self.subTest(v=v, vb=vb, e=e, kind=kind):
                    geometry = ({"point": (0,), "normal": (1,)} if kind == "hyperplane"
                                else {"center": (-1,), "radius": 1})
                    wall = {"kind": kind, **geometry, "velocity": (vb,)}
                    trace = cp.trace_bounces((1,), (v,), [wall], restitution=e, max_time=2)
                    self.assertEqual(trace["bounce_count"], 1)
                    self.assertEqual(trace["total_external_work"], w)
                    self.assertEqual(trace["total_dissipated_energy"], d)
                    self.assertEqual(trace["final_kinetic_energy"], k)
                    self.assert_energy_trace(trace)
        away = {"kind": "hyperplane", "point": (0,), "normal": (1,), "velocity": (-1,)}
        for trace in (cp.trace_bounces((1,), (0,), [away], max_time=2),
                      cp.trace_bounces((1,), (2,), [], max_time=2),
                      cp.trace_bounces((1,), (-2,), [away], max_bounces=0)):
            self.assertEqual(trace["bounce_count"], 0)
            self.assertEqual(trace["total_external_work"], 0.0)
            self.assertEqual(trace["total_dissipated_energy"], 0.0)
            self.assertEqual(trace["energy_balance_residual"], 0.0)
            self.assert_energy_trace(trace)

    def test_energy_balance_multiple_and_simultaneous_contacts(self):
        walls = [
            {"kind": "hyperplane", "id": "x", "point": (0, 0), "normal": (1, 0), "velocity": (1, 0)},
            {"kind": "hyperplane", "id": "y", "point": (0, 0), "normal": (0, 1),
             "velocity": (0, 2), "restitution": 0.5},
        ]
        for order in (walls, walls[::-1]):
            trace = cp.trace_bounces((1, 2), (0, 0), order, max_time=1)
            self.assertEqual([event["time"] for event in trace["events"]], [1, 1])
            self.assertEqual(trace["waypoint_times"], [0, 1])
            self.assertEqual(trace["total_external_work"], 8)
            self.assertEqual(trace["total_dissipated_energy"], 1.5)
            self.assertEqual(trace["final_kinetic_energy"], 6.5)
            self.assertEqual({event["obstacle_id"]: event["external_work"] for event in trace["events"]},
                             {"x": 2, "y": 6})
            self.assert_energy_trace(trace)
            limited = cp.trace_bounces((1, 2), (0, 0), order, max_bounces=1)
            self.assertEqual(limited["bounce_count"], 0)
            self.assert_energy_trace(limited)
        walls = [
            {"kind": "hyperplane", "point": (0,), "normal": (1,), "velocity": (1,)},
            {"kind": "hyperplane", "point": (5,), "normal": (-1,)},
        ]
        trace = cp.trace_bounces((1,), (0,), walls, max_bounces=3)
        self.assertEqual([event["external_work"] for event in trace["events"]], [2, 0, 6])
        for event, expected in zip(trace["events"], (1, 3, 11 / 3), strict=True):
            self.assertAlmostEqual(event["time"], expected, places=12)
        self.assertEqual(trace["total_external_work"], 8)
        self.assertEqual(trace["final_kinetic_energy"], 8)
        self.assert_energy_trace(trace)
        radial = cp.trace_bounces((0, 0), (1, 1),
                                  [{"kind": "spherical_cavity", "center": (0, 0), "radius": 1}],
                                  restitution=0, max_time=2)
        self.assertEqual(radial["events"][0]["kinetic_energy_after"], 0)
        self.assert_energy_trace(radial)

    @unittest.skipUnless(os.getenv("SSIS_STRUCTURE_PROVIDER_ROOT"), "DRAgoWing provider not staged")
    def test_dragowing_energy_observations_in_rich_markdown(self):
        root = Path(os.environ["SSIS_STRUCTURE_PROVIDER_ROOT"]) / "DRAgoWing"
        walls = [
            {"kind": "hyperplane", "point": (0, 0), "normal": (1, 0), "velocity": (1, 0)},
            {"kind": "hyperplane", "point": (0, 0), "normal": (0, 1),
             "velocity": (0, 2), "restitution": 0.5},
        ]
        trace = cp.trace_bounces((1, 2), (0, 0), walls, max_time=1)
        times = [0.0, *(event["time"] for event in trace["events"])]
        work, loss = [0.0], [0.0]
        for event in trace["events"]:
            work.append(math.fsum((work[-1], event["external_work"])))
            loss.append(math.fsum((loss[-1], event["dissipated_energy"])))
        payload = {"title": "衝突エネルギー収支", "x_title": "時刻 (s)", "y_title": "エネルギー (J)",
                   "series": [{"x": times, "y": values, "name": name, "mode": "markers"}
                              for name, values in (
                                  ("運動エネルギー", [trace["initial_kinetic_energy"],
                                                  *(event["kinetic_energy_after"] for event in trace["events"])]),
                                  ("累積外部仕事", work), ("累積散逸", loss),
                                  ("衝突収支残差", [0.0, *(event["energy_balance_residual"]
                                                        for event in trace["events"])]))]}
        subprocess.run(
            [sys.executable, "-I", "-S", "-c", """
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "vendor/markdown"))
import dragowing
import markdown
payload = json.load(sys.stdin)
fence = dragowing.figure_markdown("multi-series", **payload)
body = "\\n".join(fence.splitlines()[1:-1])
spec = dragowing.figure_fence_spec(body)
for expected, actual in zip(payload["series"], spec["data"], strict=True):
    assert actual["x"] == expected["x"] == [0.0, 1.0, 1.0]
    assert actual["y"] == expected["y"]
    assert actual["name"] == expected["name"]
assert spec["layout"]["xaxis"]["title"]["text"] == "時刻 (s)"
assert spec["layout"]["yaxis"]["title"]["text"] == "エネルギー (J)"
html = markdown.markdown_to_html(fence, fence_renderers={"dragowing-figure": dragowing.figure_fence_html})
assert "data:image/svg+xml;base64," in html and "衝突エネルギー収支" in html
for color in (False, True):
    text = markdown.markdown_to_terminal(fence, color=color, width=100,
                                         fence_renderers={"dragowing-figure": dragowing.figure_fence_text})
    assert all(series["name"] in text for series in payload["series"])
    assert "6.5" in text and "1.5" in text and "8.0" in text
""", str(root.resolve())],
            input=json.dumps(payload, ensure_ascii=False, allow_nan=False), text=True, check=True, timeout=30,
        )

    def test_orthogonal_contacts_share_the_same_instant(self):
        square = cp.polygon_segments([(0, 0), (2, 0), (2, 2), (0, 2)])
        for walls in (square, square[::-1], cp.box_walls((0, 0), (2, 2))):
            for end_time in (1, 2):
                with self.subTest(first=walls[0]["id"], end_time=end_time):
                    trace = cp.trace_bounces((1, 1), (1, 1), walls, max_time=end_time)
                    self.assertEqual([ev["time"] for ev in trace["events"]], [1, 1])
                    self.assertEqual(trace["final_velocity"], (-1, -1))
                    self.assertEqual(trace["final_position"], (3 - end_time,) * 2)
                    self.assertAlmostEqual(trace["total_path_length"], math.sqrt(2) * end_time)
        limited = cp.trace_bounces((1, 1), (1, 1), square, max_bounces=1)
        self.assertEqual(limited["terminated_by"], "max_bounces")
        self.assertEqual(limited["bounce_count"], 0)
        rounded = cp.polygon_segments([(1, 0), (1, 1), (0, 1)], closed=False)
        cap = cp.trace_bounces((2, 2), (-1, -1), rounded, radius=0.5, max_time=2)
        self.assertEqual(cap["bounce_count"], 1)
        wedge = cp.polygon_segments([(0, 0), (2, 0), (1, 2)])
        with self.assertRaisesRegex(ValueError, "non-orthogonal"):
            cp.trace_bounces((1, 1), (0, 1), wedge, max_time=2)

    def test_cavity_sliding_requires_a_continuous_constraint(self):
        cavity = [{"kind": "spherical_cavity", "center": (0, 0), "radius": 1}]
        for start in ((1, 0), (0.5, 0), (0.001, 0)):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "cavity"):
                cp.trace_bounces(start, (0, 1), cavity, restitution=0, max_time=2)
        radial = cp.trace_bounces((0, 0), (0, 1), cavity, restitution=0, max_time=2)
        self.assertEqual(radial["terminated_by"], "stopped")
        self.assertEqual(radial["final_position"], (0, 1))
        diagonal = cp.trace_bounces((0, 0), (1, 1), cavity, restitution=0, max_time=2)
        self.assertEqual(diagonal["final_velocity"], (0, 0))
        nearby = cp.trace_bounces((0.999999, 0), (0, 1), cavity, contact_tol=1e-4, max_bounces=1)
        self.assertAlmostEqual(nearby["elapsed_time"], math.sqrt(1 - 0.999999**2), places=12)

    def test_grazing_a_sphere_does_not_consume_a_bounce(self):
        sphere = {"kind": "sphere", "center": (1, 0), "radius": 1}
        trace = cp.trace_bounces((0, 1), (1, 0), [sphere], max_bounces=1, max_time=2)
        self.assertEqual(trace["bounce_count"], 0)
        self.assertEqual(trace["final_position"], (2, 1))

    def test_invalid_inputs_and_overlap_rejection(self):
        for bad_num in (True, False, float("nan"), float("inf"), -float("inf"), "1"):
            with self.subTest(bad_num=bad_num), self.assertRaises(ValueError):
                cp.reflect_vector((bad_num, 0.0), (1.0, 0.0))
        for bad_tol in (None, True, False, -1e-6, float("nan"), float("inf"), "0"):
            with self.subTest(bad_tol=bad_tol), self.assertRaises(ValueError):
                cp.toi_sphere_hyperplane((1.0, 0.0), (-1.0, 0.0), 0.1, (0.0, 0.0), (1.0, 0.0), contact_tol=bad_tol)
        for bad_e in (-0.1, 1.1, True):
            with self.subTest(bad_e=bad_e), self.assertRaises(ValueError):
                cp.reflect_vector((1.0, 0.0), (1.0, 0.0), restitution=bad_e)
        for bad_vec in ("12", b"12", (), (1.0, 2.0, 3.0)):
            with self.subTest(bad_vec=bad_vec), self.assertRaises(ValueError):
                cp.reflect_vector(bad_vec, (1.0, 0.0))
        with self.assertRaises(ValueError):
            cp.reflect_vector((1.0, 0.0), (0.0, 0.0))
        with self.assertRaises(ValueError):
            cp.box_walls((0.0, 0.0), (1.0, 1.0), open_faces="+y")
        with self.assertRaises(ValueError):
            cp.box_walls((0.0, 0.0), (1.0, 1.0), open_faces=("+z",))
        with self.assertRaises(ValueError):
            cp.trace_bounces((0.0, 0.0), (0.0, 0.0), [{"kind": "hyperplane", "point": (1.0, 0.0), "normal": (1.0, 0.0)}], max_bounces=0)
        with self.assertRaises(ValueError):
            cp.trace_bounces((0.5, 0.0), (0.0, 0.0), [{"kind": "sphere", "center": (0.0, 0.0), "radius": 1.0}], radius=0.5)
        with self.assertRaises(ValueError):
            cp.trace_bounces((5.0, 0.0), (0.0, 0.0), [{"kind": "spherical_cavity", "center": (0.0, 0.0), "radius": 2.0}], radius=0.2)
        with self.assertRaises(ValueError):
            cp.trace_bounces((1.0, 0.1), (0.0, 0.0), cp.polygon_segments([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]], segment_radius=0.1), radius=0.2)
        with self.assertRaises(ValueError):
            cp.trace_bounces((0.0, 0.0), (1.0, 0.0), [{"kind": "unknown"}], max_bounces=1)
        with self.assertRaises(ValueError):
            cp.trace_bounces((0.0, 0.0), (1.0, 0.0), [], max_bounces=True)

    @unittest.skipUnless(os.getenv("SSIS_STRUCTURE_PROVIDER_ROOT"), "DRAgoWing provider not staged")
    def test_dragowing_spatial_figure_projection(self):
        root = Path(os.environ["SSIS_STRUCTURE_PROVIDER_ROOT"]) / "DRAgoWing"
        pit = cp.trace_bounces(
            (2.0, 1.0),
            (1.5, 2.5),
            [
                *cp.box_walls((0.0, 0.0), (6.0, 6.0), open_faces=("+y",)),
                {"kind": "sphere", "id": "peg", "center": (3.0, 3.0), "radius": 0.6},
            ],
            radius=0.2,
            restitution=0.9,
            max_bounces=12,
        )
        anchors = {f"B{i}": list(ev["position"]) for i, ev in enumerate(pit["events"])}
        anchors["start"] = list(pit["initial_position"])
        anchors["peg"] = [3.0, 3.0]
        payload = {
            "anchors": anchors,
            "elements": [
                {"type": "polyline", "points": [list(p) for p in pit["waypoints"]], "name": "軌道"},
                {"type": "circle", "center": "peg", "rx": 0.6, "name": "ペグ", "fill": True},
            ],
            "title": "衝突軌道",
        }
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                """
import json, sys
from xml.etree import ElementTree
sys.path.insert(0, sys.argv[1])
import dragowing
payload = json.load(sys.stdin)
spec = dragowing.spatial_figure(**payload)
svg = ElementTree.fromstring(dragowing.figure_svg(spec))
assert svg.tag.endswith("svg")
fence = dragowing.figure_markdown("spatial", **payload)
body = "\\n".join(fence.splitlines()[1:-1])
text = dragowing.figure_fence_text(body)
assert "衝突軌道" in text and "peg" in text
""",
                str(root.resolve()),
            ],
            input=json.dumps(payload, allow_nan=False),
            text=True,
            check=True,
            timeout=30,
        )


if __name__ == "__main__":
    unittest.main()
