# Spring-launch time contract

SSIS owns the independent ideal analytic solution; FFSS owns the discrete integration.
Both measure acceleration from compressed rest to release, flight from release to
ground, and total as their sum. Horizontal range begins at the release point.
All times are seconds, distance metres, speed metres/second, energy joules.

| Field | Meaning |
| --- | --- |
| `acceleration_time_s` | Compressed rest → spring release |
| `flight_time_s` | Spring release → ground |
| `total_time_s` | Sum of the two phases |
| `range_m` | Horizontal distance from release |
| `v0_mps` | Release speed |

A physically insufficient spring is represented by zero launch quantities in
SSIS (also used by the angle search); FFSS rejects it with ValueError. In
particular, initial upward motion alone is not sufficient for release with
positive speed. A physically feasible launch can still fail to resolve with a
coarse but stable numerical step; FFSS reports this separately and callers
should reduce `dt`. No drag, uniform gravity and a massless spring are assumed.

The cross-repository test uses SSIS's already locked PythDRagoras conditions
and xprobe cases. The existing native pytest lane stages the merged FFSS
revision pinned in `.github/workflows/ci.yml` (shared with the Daniell cell
regression) and reuses its DRAgoWing
checkout, including the latter's locked Markdown and SVG renderer. The tests
are collected in the existing JUnit report. No test downloads code or installs
dependencies. To run the same cases locally, stage the repositories as
`FluidFullSpeedSimulation` and `DRAgoWing` under a common directory:

```sh
SSIS_STRUCTURE_PROVIDER_ROOT=/path/to/providers python -S -m unittest discover -s tests -p test_spring_launch_cross_repo.py -v
```

Without that explicit staging, the isolated unit suite skips the cross-provider
cases; an incomplete declared staging fails.

## Presentation reuse

Use the same numeric result dictionaries without recalculating physics in the
presentation layer. DRAgoWing already supports `figure_markdown("stacked-bar", ...)`
and `figure_markdown("series", ...)` (main 5a8de48b12c08d6cdbf9f711a8aaa25f2d2e681e).
For example, with SSIS and FFSS available in the consumer:

```python
from dragowing import figure_markdown
from fluidlib.spring_launch_verlet import simulate_spring_launch
from ssislib.spring_launch_reference import analytic_launch

# launch angle in degrees, gravity in m/s^2
analytic = analytic_launch(39.3, gravity=9.8)
numeric = simulate_spring_launch(39.3, gravity=9.8)
timing = figure_markdown(
    "stacked-bar",
    labels=["SSIS", "FFSS"],
    series=[
        {"name": "Acceleration", "values": [r["acceleration_time_s"] for r in (analytic, numeric)]},
        {"name": "Flight", "values": [r["flight_time_s"] for r in (analytic, numeric)]},
    ],
    title="Spring-launch phase times",
    value_suffix=" s",
)
x, y = zip(*numeric["trajectory"])
trajectory = figure_markdown(
    "series", x=list(x), y=list(y), title="Numerical flight",
    x_title="Range [m]", y_title="Height [m]",
)
```

Append the returned fences to the existing Rich Markdown content; the existing
DRAgoWing fence renderer remains the authority. No new page or plotter is needed.
