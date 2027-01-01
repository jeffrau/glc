"""Channel-space Green functions for saved PCAT and joint Hamiltonians."""
import math
from collections import defaultdict

import numpy as np

from . import Result, TwoParticle, _order, _quad, measurements
from .experimental import CoupledResult
from .pairs import projected_spectrum

_zero = (0, 0, 0)
_eps = np.finfo(float).eps


def _adj(a):
    return a.conj().swapaxes(-2, -1)


def _hermitian(a):
    return (a + _adj(a)) * .5


def _size(a):
    return float(np.max(np.abs(a), initial=0))


def _checked(a):
    if not np.isfinite(a).all() or _size(a - _adj(a)) > 1e-10 * (1 + _size(a)):
        raise ValueError("expected finite Hermitian pair kernels")
    return _hermitian(a)


def _tensor(a):
    return np.stack((a.real, a.imag), axis=-1).tolist()


def _evaluate(table, at, order, dim):
    values = {}
    for key, series in table.items():
        if any(key[2][dim:]):
            raise ValueError("translation outside lattice dimension")
        z = 0j
        for i in range(order, -1, -1):
            z = z * at + series[i]
        if not math.isfinite(abs(z)):
            raise ValueError("nonfinite evaluated pair coefficient")
        if z:
            values[key] = z
    return values


def _prepare(result, probes, at, order, budget):
    joint = isinstance(result, CoupledResult)
    if not joint and (not isinstance(result, Result) or "two_particle" not in result):
        raise ValueError("pair_green requires a two_particle or coupled result")
    if _quad.requested(result) or _quad.requested(result["input"]):
        raise ValueError("pair_green uses binary64 and cannot evaluate quad results")
    key = "coupled" if joint else "two_particle"
    data = measurements.response_data(result, probes, pair_key=key)
    if probes is not None:
        # response_data creates new tables with complex coefficients.
        # The saved-result decoders expect serialized real/imaginary pairs.
        for section in ("dynamics", key):
            for probe in data[section]["probes"]:
                for entry in probe["transition_amplitudes"]:
                    entry["coefficients"] = [[z.real, z.imag] for z in entry["coefficients"]]
    pair = TwoParticle(data, _coupled=joint)
    order = pair.order if order is None else _order(order)
    if order > pair.order:
        raise ValueError("order exceeds the saved pair series")
    model = data["input"]["model"]
    # Handwritten spin requests can omit the native one-dimensional default.
    dim = model.get("dimension", 1)
    if dim not in (1, 2, 3):
        raise ValueError("invalid lattice dimension")
    blocks = pair.flavor_blocks
    b = len(blocks)
    _guard(16 * 16 * b*b, budget)
    if any(any(d[dim:]) for _, _, d in pair.pair_types):
        raise ValueError("pair displacement outside lattice dimension")
    # Project out *all* occupations forbidden by each block's statistics.
    forbidden = []
    for i, a in enumerate(blocks):
        if "local_schema" in data or model["sites"][a].get("twice_spin", 1) == 1:
            for j in range(i, b):
                if blocks[j] != a:
                    break  # the pair decoder validates contiguous blocks
                forbidden.append((i, j, _zero))
            _guard(16 * 16 * (b + len(forbidden))**2, budget)
    normal = data.get("sites_per_cell", data.get("blocks_per_cell"))
    if pair.probes and (type(normal) is not int or normal <= 0):
        raise ValueError("missing source normalization")
    if joint:
        result = CoupledResult(data)
        hopping = result.asymptotic_hopping
    else:
        hopping = result.hopping
    for table in ([hopping, result.single_block] if joint else [hopping]):
        if any((a, a, _zero) not in table for a in range(b)):
            raise ValueError("missing diagonal hopping")
        for (i, j, d), c in table.items():
            rev = table.get((j, i, tuple(-x for x in d)))
            if rev is None or any(abs(x - y.conjugate()) > 1e-10 * (1 + abs(x))
                                  for x, y in zip(c, rev)):
                raise ValueError("non-Hermitian hopping")

    def evaluate(table):
        return _evaluate(table, at, order, dim)

    h = evaluate(hopping)
    first, second = np.zeros(b), np.zeros(b)
    for (i, _, d), z in h.items():
        first[i] += abs(z) * sum(map(abs, d))
        second[i] += abs(z) * sum(x*x for x in d)
    spread = (2 * np.pi * max(first), np.pi**2 * max(second))
    interaction = evaluate(pair.interaction)
    conversion = evaluate(result.conversion) if joint else {}
    single = evaluate(result.single_block) if joint else {}
    sources = []
    for name, t, meta in zip(pair.probes, pair.transitions, data.get("dynamics", {}).get("probes", [])):
        positions = np.asarray([x["position"] for x in meta["components"]], float)
        if positions.shape != (len(positions), 3) or not np.isfinite(positions).all():
            raise ValueError("invalid source positions")
        one = evaluate(result.single_amplitudes[name]) if joint else {}
        sources.append((positions, evaluate(t), one))
    return dict(order=order, dim=dim, h=h, b=b, spread=spread, joint=joint, forbidden=forbidden,
                single=single, conversion=conversion, interaction=interaction, sources=sources,
                normal=normal, probes=pair.probes)


def _guard(estimate, budget):
    if estimate > budget:
        raise ValueError(f"pair_green estimated workspace {estimate} exceeds max_workspace_bytes")


def _channels(q, *, b, joint, forbidden, interaction, conversion, single, sources, normal,
              budget, **unused):
    # Anchor-cell gauge. The output pair centre cancels, the input probe
    # centre (including bond centres and cell offsets) must stay.
    def phase(d):
        return np.exp(2j * np.pi * np.dot(q, d))

    v = defaultdict(complex)
    for (i, j, d), z in interaction.items():
        v[i, j] += z * phase(d)
    active = sorted({i for key, z in v.items() if z for i in key})
    rows = set(active)
    rows.update(t for t, _, _ in conversion)
    for _, amplitudes, _ in sources:
        rows.update(t for t, _, _ in amplitudes)
    states = forbidden + sorted(rows)
    index = {t: i for i, t in enumerate(states)}
    f, n, s, p = len(forbidden), len(active), b if joint else 0, len(sources)
    # Include the dense channel factorization and the single and source blocks.
    _guard(16 * 16 * (len(states) + s + p + b)**2, budget)
    vi = {t: i for i, t in enumerate(active)}
    matrix = np.zeros((n, n), complex)
    for (i, j), z in v.items():
        if z:
            matrix[vi[i], vi[j]] = z
    w, u = np.linalg.eigh(_checked(matrix))
    keep = w != 0
    w = w[keep]
    # V = W J W*, zero inverse coupling for exact hard-core constraints.
    # Conversion columns couple this same free resolvent to zI-H_single.
    m = f + len(w)
    columns = np.zeros((len(states), m+s+p), complex)
    columns[:f, :f] = np.eye(f)
    if n:
        columns[[index[t] for t in active], f:m] = u[:, keep] * np.sqrt(abs(w))
    for (t, j, d), z in conversion.items():
        columns[index[t], m+j] += z * phase(d)
    base = np.zeros((m+s, m+s), complex)
    base[f:m, f:m] = np.diag(np.sign(w))
    for (i, j, d), z in single.items():
        base[m+i, m+j] -= z * phase(d)
    bare = np.zeros((m+s, p), complex)
    for j, (positions, pair, one) in enumerate(sources):
        for (t, a, d), z in pair.items():
            columns[index[t], m+s+j] += z * phase(positions[a] + d) / math.sqrt(normal)
        for (i, a, d), z in one.items():
            bare[m+i, j] += z * phase(positions[a] + d) / math.sqrt(normal)
    probe = columns[:, m+s:]
    total = _adj(probe) @ probe + _adj(bare) @ bare
    if not np.isfinite(columns).all() or not np.isfinite(total).all():
        raise ValueError("nonfinite channels or source amplitudes")
    bound = _size(w) + np.linalg.norm(columns[:, m:m+s]) + np.linalg.norm(base[m:, m:])
    return states, columns, _checked(base), m, bare, total, float(bound)


def _merge(intervals):
    union = []
    for low, high in sorted(intervals):
        if not union or low > union[-1][1]:
            union.append([float(low), float(high)])
        else:
            union[-1][1] = max(float(high), union[-1][1])
    return union


def _continuum(values, spread, mesh, b):
    bands = values.reshape(-1, b, b)
    low, high = bands.min(axis=0), bands.max(axis=0)
    # Weyl for sorted bands, multilinear interpolation and the variational
    # principle at the outer edges, as in the open-box solver.
    linear, quadratic = spread[0] / mesh, spread[1] / mesh**2
    floor, ceiling = low.min() - quadratic, high.max() + quadratic
    bounds = [(max(floor, a-linear), min(ceiling, c+linear))
              for a, c in zip(low.flat, high.flat)]
    return _merge(zip(low.flat, high.flat)), _merge(bounds)


def _project(q, mesh, states, columns, h, b, dim, budget, nf, p):
    count = mesh**dim
    size = count*b*b
    rows, width = columns.shape
    # Inversion fixes either one or two points on each axis. Projecting
    # needs phi and X together. Subsequent solves need X, X* and X/(z-D).
    reduced = (count + (1 if mesh % 2 else 2)**dim) // 2 * b*b
    peak = max(rows + width, 3*width)
    estimate = 16 * (size * 20 + reduced * peak + 16*(rows+width+b)**2 + 4*nf*p*p)
    _guard(estimate, budget)
    if count > 10_000_000:
        raise ValueError("pair_green mesh exceeds ten million points")
    # The two factors at Q/2 +/- p have the same eigenbasis table up to
    # inversion of the mesh. Using that permutation also fixes the gauge
    # at band degeneracies.
    indices = np.indices((mesh,)*dim).reshape(dim, -1)
    reverse = np.ravel_multi_index(tuple((-indices) % mesh), (mesh,)*dim)
    k = q[:dim] * .5 + indices.T / mesh
    bands = np.zeros((count, b, b), complex)
    for (i, j, d), z in h.items():
        bands[:, i, j] += z * np.exp(2j * np.pi * (k @ d[:dim]))
    e, a = np.linalg.eigh(_checked(bands))
    values = e[:, :, None] + e[reverse, None, :]
    # Exchange partners have identical energies and projected amplitudes.
    # Retain one mesh representative, weighting each nonfixed orbit twice.
    sample = np.flatnonzero(np.arange(count) <= reverse)
    partner = reverse[sample]
    weights = np.sqrt(np.where(sample == partner, .5, 1.) / count)
    # Summing both assignments gives the normalized unordered pair. A
    # physical same-flavour double has an extra factor of 1/sqrt(2).
    phi = np.empty((rows, len(sample)*b*b), complex)
    for r, (i, j, d) in enumerate(states):
        phase = np.exp(2j * np.pi * (k @ d[:dim]))
        x = a[sample, i, :, None] * a[partner, j, None, :] * phase[partner, None, None]
        x += a[sample, j, :, None] * a[partner, i, None, :] * phase[sample, None, None]
        x *= weights[:, None, None]
        if i == j and d == _zero:
            x /= math.sqrt(2)
        phi[r] = x.ravel()
    projected = _adj(columns) @ phi
    return values, values[sample].ravel(), projected, int(estimate)


def _kernel(base, m, z, projected):
    k = base - projected
    if m < len(k):
        k[m:, m:] += z * np.eye(len(k)-m)
    return k


def _poles(values, x, base, m, bare, continuum, bounds, bound):
    """Each ordered eigenvalue of K increases in each free spectral gap."""
    n = len(base)
    if not n:
        return []
    left, right = x[:n], x[n:]
    adj = _adj(left).copy()
    scale = 1 + _size(values) + bound
    guard = 256 * _eps * scale
    # K' = diag(0,I) + X (z-D)^(-2) X*. Definite even with zeros in J.
    def eigen(z):
        k = _kernel(base, m, z, (left / (z - values)) @ adj)
        return np.linalg.eigh(_hermitian(k))

    def find(lo, hi, index):
        # Safeguarded eigenvalue Newton, with inertia bisection across
        # crossings. Never follow a fixed eigenvector through a degeneracy.
        z = (lo + hi) / 2
        for step in range(100):
            w, u = eigen(z)
            y = w[index]
            if y < 0:
                lo = z
            else:
                hi = z
            if hi-lo <= 8*_eps*scale or y == 0:
                return z
            v = u[:, index]
            coeff = (v.conj() @ left) / (z-values)
            slope = np.vdot(coeff, coeff).real + np.vdot(v[m:], v[m:]).real
            if not slope > 0:
                raise ArithmeticError("singular projected norm")
            new = z - y / slope
            if abs(new-z) <= 4*_eps*scale:
                return z
            z = new if lo < new < hi and step % 5 != 4 else (lo + hi)/2
        raise ArithmeticError("pair pole search did not converge")

    poles = []
    # Also search the strip between the sampled edge and its error bound.
    # A root there forces refinement, even if both coarse enclosures hide it.
    lower = [-scale] + [edge[1] + guard for edge in continuum]
    upper = [edge[0] - guard for edge in continuum] + [scale]
    for gap, (lo, hi) in enumerate(zip(lower, upper)):
        if lo >= hi:
            continue
        low, high = eigen(lo)[0], eigen(hi)[0]
        start, stop = int(np.sum(high < 0)), int(np.sum(low < 0))
        if start > stop:
            raise ArithmeticError("inconsistent pair inertia near an edge")
        while stop > start:
            z = find(lo, hi, stop-1)
            # Inertia just beyond the root counts all members of a
            # degenerate multiplet without finding the same root again.
            next_stop = start
            if stop-start > 1:
                next_stop = int(np.sum(eigen(min(hi, z+guard))[0] < 0))
                if not start <= next_stop < stop:
                    raise ArithmeticError("unresolved pair multiplicity")
            null = eigen(z)[1][:, next_stop:stop]
            a = (_adj(null) @ left) / (z-values)
            norm = a @ _adj(a) + _adj(null[m:]) @ null[m:]
            # Sum the residue of the whole degenerate subspace. The
            # derivative metric accounts for propagation outside the core.
            amp = _adj(null) @ bare + a @ _adj(right)
            tensor = _adj(amp) @ np.linalg.solve(_hermitian(norm), amp)
            if not np.isfinite(tensor).all():
                raise ArithmeticError("nonfinite pole residue")
            location = "below" if gap == 0 else "above" if gap == len(continuum) else "gap"
            distance = max(0., min(max(a-z, z-c) for a, c in bounds))
            poles.append(dict(energy=float(z), multiplicity=stop-next_stop, location=location,
                              edge_distance=float(distance), tensor=_hermitian(tensor)))
            stop = next_stop
    return poles


def _broadened(values, x, base, m, bare, grid, eta):
    # Retain the two distinct retarded cross blocks. Taking one's adjoint
    # would incorrectly conjugate z in the other.
    n = len(base)
    adj = _adj(x).copy()
    out = []
    for omega in grid:
        z = complex(omega, eta)
        pi = (x / (z-values)) @ adj
        k = _kernel(base, m, z, pi[:n, :n])
        g = pi[n:, n:] + (_adj(bare) + pi[n:, :n]) @ np.linalg.solve(k, bare + pi[:n, n:])
        out.append((_adj(g) - g) / (2j*np.pi))
    a = np.asarray(out)
    if not np.isfinite(a).all():
        raise ArithmeticError("nonfinite retarded response")
    return a


def _compare(poles, previous, tol):
    # Do not transfer a successful comparison to a different pole when an
    # edge moves or a multiplet splits.
    stable = previous is not None and len(previous) == len(poles)
    for i, pole in enumerate(poles):
        pole["status"] = "unresolved"
        if stable:
            old = previous[i]
            shift = abs(pole["energy"]-old["energy"])
            dt = _size(pole["tensor"]-old["tensor"])
            pole.update(mesh_shift=shift, tensor_change=dt)
            if (old["location"] == pole["location"] and old["multiplicity"] == pole["multiplicity"]
                    and shift <= tol*(1 + abs(pole["energy"]))
                    and shift < .1 * pole["edge_distance"]
                    and dt <= tol*(1 + _size(pole["tensor"]))):
                pole["status"] = {"below": "bound", "above": "antibound", "gap": "in_gap"}[pole["location"]]
    return stable and all(p["status"] != "unresolved" for p in poles)


def _solve(q, spec, mesh, limit, tol, grid, eta, find_poles, budget):
    states, columns, base, m, bare, total, bound = _channels(q, budget=budget, **spec)
    b, dim, probes = spec["b"], spec["dim"], spec["probes"]
    # Neither the relative cells nor the hopping harmonics should alias.
    radius = max((max(map(abs, d)) for table in (states, spec["h"])
                  for _, _, d in table), default=0)
    if mesh <= 2*radius:
        raise ValueError(f"mesh must exceed twice the support radius {radius}")
    old_poles = old_curve = curve = delta = None
    while True:
        bands, values, x, estimate = _project(q, mesh, states, columns, spec["h"], b, dim,
                                              budget, len(grid), len(probes))
        continuum, bounds = _continuum(bands, spec["spread"], mesh, b)
        poles = _poles(values, x, base, m, bare, continuum, bounds, bound) if find_poles else []
        pole_ok = _compare(poles, old_poles, tol)
        curve_ok = True
        if grid:
            curve = _broadened(values, x, base, m, bare, grid, eta)
            delta = None if old_curve is None else _size(curve-old_curve)
            curve_ok = delta is not None and delta <= tol*(1 + _size(curve))
        del bands, values, x
        if (pole_ok and curve_ok) or mesh*2 > limit:
            break
        old_curve, old_poles = curve, poles
        mesh *= 2

    point = dict(algorithm="pair_green", q=q.tolist(), order=spec["order"], mesh=mesh,
                 mesh_converged=pole_ok and curve_ok, estimated_workspace_bytes=estimate,
                 channels=len(base), excluded=len(spec["forbidden"]), continuum=continuum,
                 enclosure=bounds, poles_searched=find_poles, candidates=poles)
    for pole in poles:
        tensor = pole.pop("tensor")
        if probes:
            pole["tensor"] = _tensor(tensor)
    if probes:
        response = dict(probes=list(probes), total_tensor=_tensor(total))
        if grid:
            response.update(frequencies=grid, eta=eta, structure_factor=_tensor(curve),
                            mesh_change=delta, mesh_converged=curve_ok)
        point["response"] = response
    return projected_spectrum(point)


def solve(result, momenta, *, at, order, mesh, max_mesh, tolerance, frequencies, eta, probes,
          find_poles, max_workspace_bytes):
    mesh = _order(mesh, "mesh")
    budget = _order(max_workspace_bytes, "max_workspace_bytes")
    tol = float(tolerance)
    at = float(at)
    if mesh < 2 or not math.isfinite(at) or not math.isfinite(tol) or tol <= 0:
        raise ValueError("expected mesh >= 2, finite at and positive finite tolerance")
    spec = _prepare(result, probes, at, order, budget)
    if max_mesh is None:
        max_mesh = max(2*mesh, {1: 4096, 2: 256, 3: 64}[spec["dim"]])
    limit = _order(max_mesh, "max_mesh")
    if limit < 2*mesh:
        raise ValueError("max_mesh must permit at least one mesh doubling")
    grid = [] if frequencies is None else list(map(float, frequencies))
    if frequencies is not None or eta is not None:
        if (not grid or not all(map(math.isfinite, grid)) or eta is None
                or not math.isfinite(eta) or eta <= 0 or not spec["probes"]):
            raise ValueError("supply saved probes, finite frequencies and positive finite eta together")
        eta = float(eta)
    if type(find_poles) is not bool or (not find_poles and not grid):
        raise ValueError("use find_poles=True or request a broadened spectrum")
    points = []
    for vector in momenta:
        q = np.asarray(vector, float)
        if q.ndim != 1 or not 1 <= len(q) <= 3 or not np.isfinite(q).all():
            raise ValueError("expected finite momentum vectors with one to three entries")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            point = _solve(np.pad(q, (0, 3-len(q))), spec, mesh, limit, tol,
                           grid, eta, find_poles, budget)
        point["lambda"] = at
        points.append(point)
    if not points:
        raise ValueError("supply at least one momentum")
    return points
