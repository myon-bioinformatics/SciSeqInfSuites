# Ideal thermal references

The standalone MIT-licensed `ssislib/thermal_reference.py` transfers the three
reference expressions from [FFSS at 7e6d29a](https://github.com/myon-bioinformatics/FluidFullSpeedSimulation/blob/7e6d29a3c159257451262d025bd87475bab24ed8/fluidfullspeedsimulation.py).
The original notice is in `ssislib/LICENSE.ffss-MIT`.

All APIs accept finite Celsius temperatures strictly above absolute zero,
with cold <= hot. They convert to absolute temperature for the ratios.

- `carnot_efficiency(cold_c, hot_c)`: (Th-Tc)/Th.
- `curzon_ahlborn_efficiency(cold_c, hot_c)`: 1-sqrt(Tc/Th), rationalized
  for near-equal temperatures. This is a maximum-power result of an
  endoreversible heat engine with Newtonian heat transfer, not a universal bound.
- `carnot_heating_cop(cold_c, hot_c)`: Th/(Th-Tc), defined only for Th>Tc.
  It is the heating COP, not the cooling COP.

Equal reservoirs give zero engine efficiency, and undefined heating COP.
Nonfinite, reversed, below-absolute-zero and numerically unrepresentable
results are rejected. Rounding can yield 1 at extreme temperature ratios.
The Celsius difference is evaluated before conversion to reduce cancellation.

Sources: [OpenStax University Physics, Carnot cycle](https://openstax.org/books/university-physics-volume-2/pages/4-5-the-carnot-cycle)
and [Curzon-Ahlborn model and its assumptions](https://doi.org/10.1088/2399-6528/ad5f0f).

SSIS owns these independent reference calculations; FFSS retains plant,
heat-pump and simulation models and their observed acceptance criteria.
No actual device performance is predicted by these ideal equations.
The provider is not a completed transfer until FFSS switches to it and removes
its old functions.
