"""Independent AC power transmission & ideal transformer reference (stdlib only).

Computes line current I = P / V, Joule heat loss P_loss = (P / V)^2 * R,
and ideal transformer voltage/current scaling V2 / V1 = N2 / N1 = I1 / I2.
"""

from ssislib.vacuum_validation import _finite


def transmission_loss(power_w, voltage_v, line_resistance_ohm):
    """Return current, Joule loss, delivered power, and efficiency."""
    power = _finite(power_w, "power_w", nonnegative=True)
    voltage = _finite(voltage_v, "voltage_v", positive=True)
    resistance = _finite(line_resistance_ohm, "line_resistance_ohm", nonnegative=True)
    current = power / voltage
    loss = (current ** 2) * resistance
    delivered = power - loss
    efficiency = (delivered / power) if power > 0 else 1.0
    return {
        "current_a": current,
        "loss_w": loss,
        "delivered_w": delivered,
        "efficiency": efficiency,
    }


def ideal_transformer(v_primary, n_primary, n_secondary, *, i_primary=None):
    """Return secondary voltage (and current when i_primary is given) for an ideal transformer."""
    v1 = _finite(v_primary, "v_primary", nonnegative=True)
    n1 = _finite(n_primary, "n_primary", positive=True)
    n2 = _finite(n_secondary, "n_secondary", positive=True)
    ratio = n2 / n1
    out = {"turns_ratio": ratio, "v_secondary": v1 * ratio}
    if i_primary is not None:
        i1 = _finite(i_primary, "i_primary", nonnegative=True)
        out["i_secondary"] = i1 / ratio
        out["power_w"] = v1 * i1
    return out
