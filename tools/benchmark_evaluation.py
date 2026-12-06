"""SSIS benchmark protocol and evidence adapter; calculations are vendored."""
from itertools import permutations

from ssislib import load_vendored

_sak = load_vendored("ssis_sakanalytics", "vendor/sakanalytics.py")
_conditions = load_vendored("ssis_pyth_conditions", "vendor/pyth_conditions.py")
_xprobe = load_vendored("ssis_xprobe", "vendor/xprobe.py")
_yourself = load_vendored("ssis_yourself", "vendor/yourself.py")
timed_call = _xprobe.timed_call


def environment():
    """Observe conditions outside the measured interval, not a comparison verdict."""
    return {"facts": _yourself.collect(), "resources": _yourself.resource_facts()}


def planned_order(methods, turn):
    """Cycle all permutations; each method occupies each position equally per cycle."""
    orders = tuple(permutations(methods))
    return orders[turn % len(orders)]


def measure_sample(sample_id, order, calls):
    """One call per declared method; no retries or exception-to-zero conversion."""
    if len(order) != len(calls) or set(order) != set(calls):
        raise ValueError("order must contain each declared method exactly once")
    results, durations = {}, {}
    for method in order:
        results[method], durations[method] = timed_call(calls[method])
    return {"id": sample_id, "order": list(order), "ns": durations}, results


def _duration(row, method):
    value = row["ns"].get(method)
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("duration must be a nonnegative integer nanosecond value or null")
    return value


def _precedes(row, key, baseline, candidate):
    order = row.get(key)
    if order is None:
        return None
    if (not isinstance(order, (list, tuple)) or
            any(type(name) is not str or not name for name in order) or
            len(set(order)) != len(order)):
        raise ValueError("execution order must contain distinct method names")
    if baseline not in order or candidate not in order:
        return None
    return _conditions.compare_condition(
        {"position": order.index(baseline)},
        {"col": "position", "op": "<", "value": order.index(candidate)})


def summarize_comparison(samples, baseline, candidate, *, include_planned=False):
    """Caller declares comparable methods and samples; no pooling, imputation or speed gate."""
    if baseline == candidate:
        raise ValueError("comparison requires distinct methods")
    pairs, actual, planned = [], [], []
    for row in samples:
        sample_id = row["id"]
        before, after = _duration(row, baseline), _duration(row, candidate)
        pairs.append((sample_id, before, after))
        outcome = (None if before is None else _conditions.compare_condition(
            {"candidate_ns": after}, {"col": "candidate_ns", "op": "<", "value": before}))
        actual.append((sample_id, _precedes(row, "order", baseline, candidate), outcome))
        if include_planned:
            planned.append((sample_id, _precedes(row, "planned_order", baseline, candidate), outcome))
    summary = _sak.paired_sample_summary(pairs)
    mass = summary["difference_mass"]
    balance = None if mass is None else _sak.pythagorean_balance(
        mass["negative"], mass["positive"], exponent=2)
    result = {"unit": "ns", "difference": "candidate_minus_baseline",
              "baseline_method": baseline, "candidate_method": candidate,
              "paired": summary,
              "magnitude_balance": {"score": balance, "exponent": 2,
                                    "kind": "descriptive_not_probability"},
              "by_baseline_precedes_candidate": _sak.conditional_observed_proportion(actual)}
    if include_planned:
        result["by_planned_baseline_precedes_candidate"] = _sak.conditional_observed_proportion(planned)
    return result
