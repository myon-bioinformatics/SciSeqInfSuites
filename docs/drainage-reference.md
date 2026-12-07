# Independent tank drainage reference

Source: [FFSS fluidlib/fluids.py at 7e6d29a](https://github.com/myon-bioinformatics/FluidFullSpeedSimulation/blob/7e6d29a3c159257451262d025bd87475bab24ed8/fluidlib/fluids.py).
MIT notice remains in `ssislib/LICENSE.ffss-MIT`.

- `poiseuille_head(h0,t,tau)`: h0 exp(-t/tau). This solves the linear
  constant-area laminar outlet model with no inflow. The supplied tau
  is in seconds, not a fitted viscosity or flow-regime calculation.
- `torricelli_empty_time(h0,A,a,Cd,g)`: A/(Cd*a) sqrt(2*h0/g).
- `torricelli_head(h0,t,A,a,Cd,g)`: h0 (1-t/T)^2 for 0<=t<T and
  zero thereafter, where T is the empty time. Constant tank area,
  constant discharge coefficient, negligible surface velocity, no inflow;
  see [Hydrology 7(2), 23, governing equation](https://doi.org/10.3390/hydrology7020023).

Depths are metres, areas square metres, t and tau seconds and g m/s^2.
h0 and t are nonnegative. tau, areas, Cd and g must be strictly positive.
Cd is the specified model coefficient, not inferred from Reynolds number.
An initially dry tank returns zero. Nonrepresentable empty-time scales
(including overflow/underflow in the intermediate ratio) are rejected;
ordinary floating-point rounding and underflow still apply to depth.

Tests independently check landmarks, monotonicity, dry cutoff, scaling,
finite-difference agreement with governing equations, and invalid domains.
The reference does not implement pipe hydraulics, Reynolds-number validity,
or any numerical simulation. FFSS retains those model responsibilities.
The transfer is incomplete until FFSS adopts these functions and retires
its local analytic implementations; no new CLI or workflow.
