# Independent shallow-water reference

SSIS owns the analytic reference in
[`ssislib/shallow_water_reference.py`](../ssislib/shallow_water_reference.py).
It was transferred from FluidFullSpeedSimulation (FFSS) at
[`ab88f77`](https://github.com/myon-bioinformatics/FluidFullSpeedSimulation/blob/ab88f77c39da712283f5b65ea93a8f6760b3cf4e/fluidfullspeedsimulation.py)
and retains its [MIT license](../ssislib/LICENSE.ffss-MIT).
FFSS owns simulation state, flow laws, front measurements and acceptance
criteria for its own model. This module imports only Python's `math`.

## Scientific assumptions and equations

Ritter's reference assumes a one-dimensional, horizontal, frictionless channel,
instantaneous release, a dry downstream bed, and an initially resting,
semi-infinite upstream reservoir. With dam position x=0, initial depth h0>0
and gravitational acceleration g>0, let c0=sqrt(g*h0).

For t>0:

| Position | Depth |
| --- | --- |
| x <= -c0*t | h0 |
| -c0*t < x < 2*c0*t | (2*c0-x/t)^2/(9*g) |
| x >= 2*c0*t | 0 |

The implementation evaluates the fan in dimensionless coordinates to avoid
unnecessary squaring of large dimensional values. At t=0 it returns h0 for
x<0 and zero for x>=0; the value at the discontinuity is an explicit convention.
The signed speed of the depth-fraction contour f in [0,1] is
(2-3*sqrt(f))*c0. f=0 selects the dry front; f=1 selects the upstream fan edge.
The sign distinguishes upstream and downstream motion.

Equations and physical assumptions are documented in the University of Liege
[WOLF Ritter tutorial](https://wolf.hece.uliege.be/tutorials/wolfgpu_ritter.html).
Lengths/depths are metres, time is seconds, g is metres per second squared,
and contour speeds are metres per second. Other units must be scaled consistently.

## API and acceptance

`ritter_depth(x, t, h0, g=9.80665)` returns a scalar depth.
`ritter_isoline_speed(fraction, h0, g=9.80665)` returns a signed speed.
Inputs must be finite Python ints/floats, excluding bool; t>=0, h0>0,
g>0 and 0<=fraction<=1. Invalid values raise `ValueError`.
A nonpositive or nonfinite floating-point wave scale, or an overflowing
contour speed, is also rejected. Results use ordinary binary floating point,
not certified interval arithmetic.

The provider tests check independently specified profile landmarks, the initial
step, contour signs, similarity, unit scaling, integrated water conservation,
monotonicity, physical bounds and invalid inputs. They run without FFSS or any
third-party package:

```sh
python -S -m unittest discover -s tests -p test_shallow_water_reference.py -v
```

The analytic solution is not evidence that an arbitrary numerical engine
implements these equations. In particular, FFSS's inertia-free flow model has
different assumptions; its experiment must keep reporting discrepancies and
model limits. FFSS's comparison/measurement tests remain consumer-owned.
This transfer adds no CLI, simulation solver, statistical analysis or workflow.
