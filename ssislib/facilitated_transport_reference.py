"""Closed-form carrier-mediated facilitated membrane transport flux reference."""

from ssislib.vacuum_validation import _finite


def facilitated_transport_flux(
    *,
    c_out: float = 2.0,
    c_in: float = 0.2,
    j_max: float = 0.5,
    k_t: float = 0.4,
) -> dict[str, float]:
    """Return unidirectional influx, efflux, and net facilitated transport flux."""
    cout = _finite(c_out, "c_out", nonnegative=True)
    cin = _finite(c_in, "c_in", nonnegative=True)
    jmax = _finite(j_max, "j_max", positive=True)
    kt = _finite(k_t, "k_t", positive=True)

    influx = jmax * (cout / (kt + cout)) if cout > 0.0 else 0.0
    efflux = jmax * (cin / (kt + cin)) if cin > 0.0 else 0.0

    return {
        "influx": influx,
        "efflux": efflux,
        "net_flux": influx - efflux,
    }
