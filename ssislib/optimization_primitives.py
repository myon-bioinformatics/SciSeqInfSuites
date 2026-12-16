"""General-purpose simulated annealing and PathFinder negotiated congestion routing (stdlib only)."""

from __future__ import annotations

import heapq, math, random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ssislib.vacuum_validation import _finite

__all__ = (
    "cooling_temperature",
    "grid_graph",
    "negotiated_congestion_route",
    "placement_energy",
    "shortest_path",
    "simulated_annealing",
)


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if type(value) is not int or (value < 0 if allow_zero else value <= 0):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {bound} integer")
    return value


def cooling_temperature(
    step: int,
    t_initial: float,
    *,
    steps: int = 1000,
    schedule: str = "exponential",
    cooling_rate: float | None = None,
    t_final: float = 1e-4,
) -> float:
    """Return temperature at ``step`` in ``[0, steps]`` for exponential, linear, or logarithmic cooling."""
    k = _positive_int(step, "step", allow_zero=True)
    total = _positive_int(steps, "steps")
    if k > total:
        raise ValueError("step must be <= steps")
    t0 = _finite(t_initial, "t_initial", positive=True)
    tf = _finite(t_final, "t_final", nonnegative=True)
    if tf > t0:
        raise ValueError("t_final must be <= t_initial")

    if schedule == "exponential":
        if cooling_rate is not None:
            rate = _finite(cooling_rate, "cooling_rate", positive=True)
            if rate > 1.0:
                raise ValueError("cooling_rate must be in (0, 1]")
        elif tf == 0.0:
            rate = 0.0 if total == 0 else (1e-12) ** (1.0 / total)
        else:
            rate = (tf / t0) ** (1.0 / total)
        return max(tf, t0 * (rate ** k))
    if schedule == "linear":
        frac = k / total
        return t0 + (tf - t0) * frac
    if schedule == "logarithmic":
        return max(tf, t0 / (1.0 + math.log1p(k)))
    raise ValueError(f"unsupported cooling schedule: {schedule!r}")


def simulated_annealing(
    initial_state: Any,
    energy_fn: Callable[[Any], float],
    neighbor_fn: Callable[[Any, random.Random], Any],
    *,
    steps: int = 1000,
    t_initial: float = 1.0,
    t_final: float = 1e-4,
    cooling_rate: float | None = None,
    schedule: str | Callable[[int], float] = "exponential",
    seed: int = 0,
    record_history: bool = False,
    history_stride: int = 1,
) -> dict[str, Any]:
    """Minimize ``energy_fn(state)`` via Metropolis-Hastings simulated annealing.

    Accepts improving moves deterministically and uphill moves with probability
    ``exp(-delta_E / T)`` to escape local minima. Returns best/final states,
    acceptance statistics, and optional convergence history.
    """
    if not callable(energy_fn) or not callable(neighbor_fn):
        raise ValueError("energy_fn and neighbor_fn must be callable")
    n_steps = _positive_int(steps, "steps", allow_zero=True)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    stride = _positive_int(history_stride, "history_stride")
    t0 = _finite(t_initial, "t_initial", positive=True)
    tf = _finite(t_final, "t_final", nonnegative=True)
    if tf > t0 and not callable(schedule):
        raise ValueError("t_final must be <= t_initial")
    if type(record_history) is not bool:
        raise ValueError("record_history must be boolean")

    rng = random.Random(seed)
    curr_state = initial_state
    curr_energy = _finite(energy_fn(curr_state), "initial energy")
    best_state = curr_state
    best_energy = curr_energy

    improving_count = 0
    uphill_accepted_count = 0
    rejected_count = 0
    history: list[dict[str, float | int]] = []

    def temp_at(step_idx: int) -> float:
        if callable(schedule):
            return _finite(schedule(step_idx), f"schedule({step_idx})", nonnegative=True)
        return cooling_temperature(
            step_idx,
            t0,
            steps=max(1, n_steps),
            schedule=schedule,
            cooling_rate=cooling_rate,
            t_final=tf,
        )

    if record_history:
        history.append(
            {
                "step": 0,
                "temperature": temp_at(0),
                "current_energy": curr_energy,
                "best_energy": best_energy,
            }
        )

    for step in range(1, n_steps + 1):
        temp = temp_at(step - 1)
        cand_state = neighbor_fn(curr_state, rng)
        cand_energy = _finite(energy_fn(cand_state), f"energy[{step}]")
        delta = cand_energy - curr_energy

        if delta <= 0.0:
            accepted = True
            if delta < 0.0:
                improving_count += 1
        elif temp > 0.0:
            exponent = -delta / temp
            prob = 0.0 if exponent < -745.0 else math.exp(exponent)
            accepted = rng.random() < prob
            if accepted:
                uphill_accepted_count += 1
        else:
            accepted = False

        if accepted:
            curr_state = cand_state
            curr_energy = cand_energy
            if curr_energy < best_energy:
                best_state = curr_state
                best_energy = curr_energy
        else:
            rejected_count += 1

        if record_history and (step % stride == 0 or step == n_steps):
            history.append(
                {
                    "step": step,
                    "temperature": temp,
                    "current_energy": curr_energy,
                    "best_energy": best_energy,
                }
            )

    return {
        "best_state": best_state,
        "best_energy": best_energy,
        "final_state": curr_state,
        "final_energy": curr_energy,
        "steps_executed": n_steps,
        "accepted_count": n_steps - rejected_count,
        "improving_count": improving_count,
        "uphill_accepted_count": uphill_accepted_count,
        "rejected_count": rejected_count,
        "history": history,
    }


def placement_energy(
    positions: Mapping[Any, Sequence[float]],
    edges: Sequence[tuple[Any, Any]] | Sequence[tuple[Any, Any, float]],
    *,
    wirelength_weight: float = 1.0,
    overlap_weight: float = 1.0,
    min_distance: float = 0.0,
    radii: Mapping[Any, float] | None = None,
    metric: str = "euclidean",
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    bound_weight: float = 10.0,
) -> float:
    """Evaluate a general N-D placement objective combining edge length, separation, and bounds."""
    if not isinstance(positions, Mapping) or not positions:
        raise ValueError("positions must be a non-empty mapping")
    w_len = _finite(wirelength_weight, "wirelength_weight", nonnegative=True)
    w_ovl = _finite(overlap_weight, "overlap_weight", nonnegative=True)
    d_min = _finite(min_distance, "min_distance", nonnegative=True)
    w_bnd = _finite(bound_weight, "bound_weight", nonnegative=True)
    if metric not in ("euclidean", "manhattan"):
        raise ValueError("metric must be 'euclidean' or 'manhattan'")

    coords: dict[Any, tuple[float, ...]] = {}
    dim: int | None = None
    for node, pt in positions.items():
        if isinstance(pt, (str, bytes, bytearray)) or not isinstance(pt, Sequence) or not pt:
            raise ValueError(f"position for {node!r} must be a non-empty coordinate sequence")
        vec = tuple(_finite(v, f"positions[{node!r}][{i}]") for i, v in enumerate(pt))
        if dim is None:
            dim = len(vec)
        elif len(vec) != dim:
            raise ValueError("all positions must share the same dimension")
        coords[node] = vec

    assert dim is not None
    node_radii: dict[Any, float] = {}
    if radii is not None:
        if not isinstance(radii, Mapping):
            raise ValueError("radii must be a mapping")
        for node in coords:
            node_radii[node] = _finite(radii.get(node, 0.0), f"radii[{node!r}]", nonnegative=True)
    else:
        node_radii = {node: 0.0 for node in coords}

    total_wire = 0.0
    for item in edges:
        if not isinstance(item, Sequence) or len(item) not in (2, 3):
            raise ValueError("each edge must be (u, v) or (u, v, weight)")
        u, v = item[0], item[1]
        ew = _finite(item[2], "edge weight", nonnegative=True) if len(item) == 3 else 1.0
        if u not in coords or v not in coords:
            raise ValueError(f"edge references unknown node: {(u, v)!r}")
        diffs = [a - b for a, b in zip(coords[u], coords[v], strict=True)]
        dist = math.hypot(*diffs) if metric == "euclidean" else math.fsum(abs(d) for d in diffs)
        total_wire += ew * dist

    total_overlap = 0.0
    keys = list(coords)
    for i in range(len(keys)):
        ki = keys[i]
        pi = coords[ki]
        ri = node_radii[ki]
        for j in range(i + 1, len(keys)):
            kj = keys[j]
            pj = coords[kj]
            req = max(d_min, ri + node_radii[kj])
            if req <= 0.0:
                continue
            dist = math.hypot(*(a - b for a, b in zip(pi, pj, strict=True)))
            if dist < req:
                gap = req - dist
                total_overlap += gap * gap

    total_bounds = 0.0
    if bounds is not None:
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("bounds must be (lower, upper)")
        lo = tuple(_finite(v, f"bounds[0][{i}]") for i, v in enumerate(bounds[0]))
        hi = tuple(_finite(v, f"bounds[1][{i}]") for i, v in enumerate(bounds[1]))
        if len(lo) != dim or len(hi) != dim:
            raise ValueError("bounds dimension must match positions")
        for i, (a, b) in enumerate(zip(lo, hi, strict=True)):
            if a > b:
                raise ValueError(f"bounds[0][{i}] must be <= bounds[1][{i}]")
        for node, p in coords.items():
            rn = node_radii[node]
            for pi, a, b in zip(p, lo, hi, strict=True):
                if pi - rn < a:
                    v_lo = a - (pi - rn)
                    total_bounds += v_lo * v_lo
                if pi + rn > b:
                    v_hi = (pi + rn) - b
                    total_bounds += v_hi * v_hi

    return w_len * total_wire + w_ovl * total_overlap + w_bnd * total_bounds


def grid_graph(
    width: int,
    height: int,
    *,
    layers: int = 1,
    diagonal: bool = False,
    blocked: Sequence[tuple[int, ...]] = (),
    step_cost: float = 1.0,
    layer_cost: float = 1.5,
) -> dict[str, Any]:
    """Build a 2D or multi-layer 3D weighted grid graph suitable for routing and pathfinding."""
    w = _positive_int(width, "width")
    h = _positive_int(height, "height")
    nz = _positive_int(layers, "layers")
    if type(diagonal) is not bool:
        raise ValueError("diagonal must be boolean")
    s_cost = _finite(step_cost, "step_cost", positive=True)
    l_cost = _finite(layer_cost, "layer_cost", positive=True)

    blocked_set = set()
    expected_dim = 2 if nz == 1 else 3
    for pt in blocked:
        if not isinstance(pt, (tuple, list)) or len(pt) != expected_dim:
            raise ValueError(f"blocked coordinates must have length {expected_dim}")
        if any(type(v) is not int for v in pt):
            raise ValueError("blocked coordinates must be integers")
        blocked_set.add(tuple(pt))

    nodes: list[tuple[int, ...]] = []
    positions: dict[tuple[int, ...], tuple[int, ...]] = {}
    if nz == 1:
        for y in range(h):
            for x in range(w):
                node = (x, y)
                if node not in blocked_set:
                    nodes.append(node)
                    positions[node] = node
    else:
        for z in range(nz):
            for y in range(h):
                for x in range(w):
                    node = (x, y, z)
                    if node not in blocked_set:
                        nodes.append(node)
                        positions[node] = node

    node_set = set(nodes)
    deltas_2d = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if diagonal:
        deltas_2d.extend([(1, 1), (1, -1), (-1, 1), (-1, -1)])

    adjacency: dict[tuple[int, ...], dict[tuple[int, ...], float]] = {n: {} for n in nodes}
    for node in nodes:
        if nz == 1:
            x, y = node
            for dx, dy in deltas_2d:
                nbr = (x + dx, y + dy)
                if nbr in node_set:
                    dist = math.hypot(dx, dy) * s_cost
                    adjacency[node][nbr] = dist
        else:
            x, y, z = node
            for dx, dy in deltas_2d:
                nbr = (x + dx, y + dy, z)
                if nbr in node_set:
                    dist = math.hypot(dx, dy) * s_cost
                    adjacency[node][nbr] = dist
            for dz in (-1, 1):
                nbr = (x, y, z + dz)
                if nbr in node_set:
                    adjacency[node][nbr] = l_cost

    return {"nodes": nodes, "adjacency": adjacency, "positions": positions}


def _normalize_adjacency(adjacency: Mapping[Any, Any]) -> dict[Any, list[tuple[Any, float]]]:
    if not isinstance(adjacency, Mapping) or not adjacency:
        raise ValueError("adjacency must be a non-empty mapping")
    norm: dict[Any, list[tuple[Any, float]]] = {}
    for u, nbrs in adjacency.items():
        if isinstance(nbrs, Mapping):
            items = list(nbrs.items())
        elif isinstance(nbrs, Sequence) and not isinstance(nbrs, (str, bytes, bytearray)):
            items = list(nbrs)
        else:
            raise ValueError(f"adjacency[{u!r}] must be a mapping or sequence of (neighbor, cost)")
        edges: list[tuple[Any, float]] = []
        for item in items:
            if not isinstance(item, Sequence) or len(item) != 2:
                raise ValueError(f"edge from {u!r} must be (neighbor, cost)")
            v, cost = item
            w = _finite(cost, f"edge weight ({u!r} -> {v!r})", nonnegative=True)
            edges.append((v, w))
        norm[u] = edges
    return norm


def shortest_path(
    adjacency: Mapping[Any, Any],
    source: Any,
    target: Any,
    *,
    node_costs: Mapping[Any, float] | None = None,
    heuristic: Callable[[Any, Any], float] | None = None,
) -> tuple[list[Any], float] | None:
    """Compute a non-negative weighted shortest path using Dijkstra or A*."""
    adj = _normalize_adjacency(adjacency)
    if source not in adj:
        raise ValueError(f"unknown source node: {source!r}")
    if target not in adj:
        raise ValueError(f"unknown target node: {target!r}")
    if heuristic is not None and not callable(heuristic):
        raise ValueError("heuristic must be callable")

    n_costs: dict[Any, float] = {}
    if node_costs is not None:
        if not isinstance(node_costs, Mapping):
            raise ValueError("node_costs must be a mapping")
        for node, val in node_costs.items():
            n_costs[node] = _finite(val, f"node_costs[{node!r}]", nonnegative=True)

    def h_val(node: Any) -> float:
        if heuristic is None:
            return 0.0
        return _finite(heuristic(node, target), "heuristic")

    if source == target:
        return [source], 0.0

    dist: dict[Any, float] = {source: 0.0}
    parent: dict[Any, Any] = {}
    seq = 0
    heap: list[tuple[float, int, float, Any]] = [(h_val(source), seq, 0.0, source)]

    while heap:
        _, _, g_u, u = heapq.heappop(heap)
        if g_u > dist.get(u, math.inf):
            continue
        if u == target:
            path: list[Any] = [target]
            cur = target
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            path.reverse()
            return path, g_u
        for v, edge_w in adj[u]:
            if v not in adj:
                raise ValueError(f"edge targets unknown node: {v!r}")
            extra = n_costs.get(v, 0.0) if v != target else 0.0
            cand = g_u + edge_w + extra
            if cand < dist.get(v, math.inf):
                dist[v] = cand
                parent[v] = u
                seq += 1
                heapq.heappush(heap, (cand + h_val(v), seq, cand, v))
    return None


def negotiated_congestion_route(
    adjacency: Mapping[Any, Any],
    nets: Sequence[Any],
    *,
    node_capacities: Mapping[Any, int] | None = None,
    default_capacity: int = 1,
    max_iterations: int = 50,
    present_factor: float = 1.0,
    present_growth: float = 1.5,
    history_factor: float = 1.0,
    heuristic: Callable[[Any, Any], float] | None = None,
    allow_shared_terminals: bool = True,
) -> dict[str, Any]:
    """Resolve multi-net routing congestion via PathFinder negotiated congestion (rip-up & reroute).

    Each iteration rips up and reroutes every net using shortest paths penalized by
    both present resource oversubscription and accumulated congestion history until
    total capacity overflow reaches zero or ``max_iterations`` is reached.
    """
    adj = _normalize_adjacency(adjacency)
    def_cap = _positive_int(default_capacity, "default_capacity")
    max_it = _positive_int(max_iterations, "max_iterations")
    p_fac = _finite(present_factor, "present_factor", positive=True)
    p_growth = _finite(present_growth, "present_growth", positive=True)
    if p_growth < 1.0:
        raise ValueError("present_growth must be >= 1.0")
    h_fac = _finite(history_factor, "history_factor", nonnegative=True)
    if type(allow_shared_terminals) is not bool:
        raise ValueError("allow_shared_terminals must be boolean")
    if isinstance(nets, (str, bytes, bytearray)) or not isinstance(nets, Sequence) or not nets:
        raise ValueError("nets must be a non-empty sequence")

    caps: dict[Any, int] = {node: def_cap for node in adj}
    if node_capacities is not None:
        if not isinstance(node_capacities, Mapping):
            raise ValueError("node_capacities must be a mapping")
        for node, cap in node_capacities.items():
            if node not in adj:
                raise ValueError(f"node_capacities references unknown node: {node!r}")
            caps[node] = _positive_int(cap, f"node_capacities[{node!r}]")

    parsed_nets: list[dict[str, Any]] = []
    seen_ids: set[Any] = set()
    for idx, raw in enumerate(nets):
        if isinstance(raw, Mapping):
            net_id = raw.get("id", f"net_{idx}")
            if "terminals" in raw:
                terms = list(raw["terminals"])
            elif "source" in raw and "target" in raw:
                terms = [raw["source"], raw["target"]]
            else:
                raise ValueError(f"net {idx} mapping requires 'source'/'target' or 'terminals'")
            weight = _finite(raw.get("weight", 1.0), f"net[{idx}].weight", positive=True)
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)) and len(raw) == 2:
            net_id = f"net_{idx}"
            terms = [raw[0], raw[1]]
            weight = 1.0
        else:
            raise ValueError(f"net {idx} must be (source, target) or a mapping")
        if len(terms) < 2:
            raise ValueError(f"net {net_id!r} requires at least 2 terminals")
        for term in terms:
            if term not in adj:
                raise ValueError(f"net {net_id!r} references unknown terminal {term!r}")
        if net_id in seen_ids:
            raise ValueError(f"duplicate net id: {net_id!r}")
        seen_ids.add(net_id)
        parsed_nets.append({"id": net_id, "terminals": terms, "weight": weight})

    history_cost: dict[Any, float] = {node: 0.0 for node in adj}
    occupancy: dict[Any, int] = {node: 0 for node in adj}
    net_paths: dict[Any, list[Any]] = {}
    net_claimed: dict[Any, set[Any]] = {}
    iteration_history: list[dict[str, Any]] = []

    def claimed_nodes(path: Sequence[Any], terminals: Sequence[Any]) -> set[Any]:
        if not allow_shared_terminals:
            return set(path)
        term_set = set(terminals)
        return {node for node in path if node not in term_set}

    def edge_cost_map(net_weight: float) -> dict[Any, float]:
        return {
            node: net_weight * (history_cost[node] + p_fac * max(0, occupancy[node] + 1 - caps[node]))
            for node in adj
        }

    def route_single_net(net: dict[str, Any], node_penalties: dict[Any, float]) -> tuple[list[Any], float]:
        terms = net["terminals"]
        total_cost = 0.0
        full_path: list[Any] = [terms[0]]
        for seg_idx in range(len(terms) - 1):
            res = shortest_path(
                adj,
                terms[seg_idx],
                terms[seg_idx + 1],
                node_costs=node_penalties,
                heuristic=heuristic,
            )
            if res is None:
                raise ValueError(f"net {net['id']!r} is disconnected between {terms[seg_idx]!r} and {terms[seg_idx + 1]!r}")
            seg_path, seg_cost = res
            full_path.extend(seg_path[1:])
            total_cost += seg_cost
        return full_path, total_cost

    def base_path_cost(path: Sequence[Any]) -> float:
        total = 0.0
        for u, v in zip(path, path[1:]):
            for nbr, w in adj[u]:
                if nbr == v:
                    total += w
                    break
        return total

    converged = False
    for it in range(1, max_it + 1):
        for net in parsed_nets:
            nid = net["id"]
            if nid in net_claimed:
                for node in net_claimed[nid]:
                    occupancy[node] -= 1
            penalties = edge_cost_map(net["weight"])
            path, _ = route_single_net(net, penalties)
            net_paths[nid] = path
            claimed = claimed_nodes(path, net["terminals"])
            net_claimed[nid] = claimed
            for node in claimed:
                occupancy[node] += 1

        congested = {node: occ for node, occ in occupancy.items() if occ > caps[node]}
        overflow = sum(occ - caps[node] for node, occ in congested.items())
        total_base_cost = math.fsum(base_path_cost(net_paths[net["id"]]) for net in parsed_nets)
        iteration_history.append(
            {
                "iteration": it,
                "overflow": overflow,
                "congested_nodes": len(congested),
                "total_cost": total_base_cost,
            }
        )
        if overflow == 0:
            converged = True
            break

        for node, occ in congested.items():
            history_cost[node] += h_fac * (occ - caps[node])
        p_fac *= p_growth

    final_congested = {node: occ for node, occ in occupancy.items() if occ > caps[node]}
    final_overflow = sum(occ - caps[node] for node, occ in final_congested.items())
    final_cost = math.fsum(base_path_cost(net_paths[net["id"]]) for net in parsed_nets)

    return {
        "converged": converged,
        "iterations": len(iteration_history),
        "final_overflow": final_overflow,
        "paths": net_paths,
        "total_cost": final_cost,
        "congested_nodes": final_congested,
        "history": iteration_history,
    }
