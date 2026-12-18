"""Series, lattice and figure calculations shared by the literature comparisons."""
import math
from fractions import Fraction

from comparison_csv import close, require, vector, write_csv


def series_value(result, observable, power):
    """Read a complete native per-spin series in its ordinary Taylor convention."""
    series = result["series"][observable + "_per_site"]
    derivative = (result["backend"] == "high_temperature" and
                  observable in ("energy", "observable", "susceptibility"))
    order = result["computed_order"] - int(derivative)
    require(series["known_order"] == order, f"Wrong known order for {observable}")
    require(0 <= power <= order, f"Missing {observable} at order {power}")
    return vector(series["coefficients"], order, observable)[power]


def branches(result, points, **kwargs):
    # Only evaluate saved hopping matrices. No cluster calculation is started.
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), "Incomplete momentum grid")
    for b, q in zip(bands, points):
        require(b["q"][:len(q)] == q and b["known_order"] == result["computed_order"],
                f"Missing band series at {q}")
    return bands


def triplets(result, points):
    energies = []
    for b in branches(result, points):
        branch, = b["branches"]
        require(branch["multiplicity"] == 3, "Expected an isolated triplet")
        energies.append(vector(branch["energy"], b["known_order"], "triplet"))
    return energies


def hopping_sum(r, n, harmonic=None, staggered=False, flavor=0):
    terms = []
    for h in r["hopping"]:
        if h["a"] == h["b"] == flavor:
            d = h["delta"][0]
            if harmonic is None or abs(d) == harmonic:
                x, y = h["coefficients"][n]
                close(y, 0, "imaginary hopping")
                terms.append(-x if staggered and d % 2 else x)
    return math.fsum(terms)


def ladder_value(result, obs, n, *, per_cell=False, alternating=False):
    if obs == "energy":
        return result["series"]["energy_per_cell" if per_cell else "energy_per_site"]["coefficients"][n]
    if obs.startswith("dispersion "):
        return hopping_sum(result, n, harmonic=int(obs.split()[1]))
    require(obs in ("gap", "boundary"), obs)
    return hopping_sum(result, n, staggered=(obs == "gap") != alternating)


def grid_value(data, model, obs, n):
    # The expansion of Tχ has one fewer power of β than χ.
    nodes = (0, 1, -1, .5, -.5, .875, -.875, .25, -.25, .75, -.75)
    if model == "grid_tri":
        nodes = (*nodes[:9], 2, -2, 4)
    m = int(obs.split("^")[1])
    chi = obs.startswith("Tchi")
    key = "susceptibility" if chi else "heat_capacity_over_kB"
    if model in ("grid_af1", "grid_af2") and n > 6:
        require(m in (0, n), "Only endpoint monomials available")
        return coefficients(data[model + ("_j1" if not m else "_j2")], key)[n+1]
    samples = [coefficients(data[f"{model}_{i}"], key)[n + int(chi)] for i in range(n+1)]
    return monomials(nodes, samples)[m]


def coefficients(r, obs):
    s = r["series"][obs + "_per_site"]
    derivative = r["backend"] == "high_temperature" and obs in ("energy", "observable", "susceptibility")
    order = r["computed_order"] - derivative
    if s["known_order"] != order or len(s["coefficients"]) != order + 1:
        raise ValueError(f"Missing powers of {obs}")
    return s["coefficients"]


def band_coefficients(result, momentum=(0, 0, 0)):
    """Require the production band series at the paper's reduced momentum."""
    matches = [b for b in result["bands"] if tuple(b["q"]) == tuple(momentum)]
    if len(matches) != 1 or "series" not in matches[0]:
        raise ValueError(f"Missing unique production band series at {momentum}")
    series = matches[0]["series"]
    order = result["computed_order"]
    values = series["coefficients"]
    if result.get("arithmetic") == "rational":
        values = [float(Fraction(v)) for v in values]
    if series["known_order"] != order or len(values) != order + 1 or not all(map(math.isfinite, values)):
        raise ValueError("Invalid production band coefficients")
    return values


def gamma(r, a, b, n, signs=(1, 1, 1)):
    z = sum(
        complex(*h["coefficients"][n]) * math.prod(s**d for s, d in zip(signs, h["delta"]))
        for h in r["hopping"]
        if (h["a"], h["b"]) == (a, b)
    )
    if not math.isfinite(abs(z)) or abs(z.imag) > 1e-11:
        raise ValueError("Non-real Fourier coefficient at a real high-symmetry point")
    return z.real


def newton(nodes, values):
    """Newton divided differences, retaining exact ratios of the returned floats."""
    terms = list(map(Fraction, values))
    if len(nodes) < len(terms):
        raise ValueError("Insufficient interpolation nodes")
    for step in range(1, len(terms)):
        for j in range(len(terms) - 1, step - 1, -1):
            terms[j] = (terms[j] - terms[j - 1]) / (Fraction(nodes[j]) - Fraction(nodes[j - step]))
    return terms


def basis(nodes):
    # Monomial coefficients of 1, (x-x0), (x-x0)(x-x1), ...
    out = [[Fraction(1)]]
    for x in nodes[:-1]:
        p = out[-1]
        out.append([a - Fraction(x) * b for a, b in zip([Fraction(0)] + p, p + [Fraction(0)], strict=True)])
    return out


def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c


def interpolate(nodes, values):
    require(len(nodes) == len(values) > 0, "Incomplete polynomial data")
    return monomials(nodes, values)


def hoppings(result, deltas):
    """Read the triplet hopping at each labeled displacement, checking all three copies."""
    order = result["computed_order"]
    if result["excitation_flavors"] != [dict(index=i, site_index=0, local_level=i+1) for i in range(3)]:
        raise ValueError("Changed triplet basis")
    by_delta = {}
    for hop in result["hopping"]:
        a, b = hop["a"], hop["b"]
        dx, dy, dz = hop["delta"]
        xs = hop["coefficients"]
        if (dz or len(xs) != order+1 or not (0 <= a < 3 and 0 <= b < 3)
                or any(not math.isfinite(x) or not math.isfinite(y) or abs(y) > 2e-13 for x, y in xs)):
            raise ValueError("Invalid hopping")
        if a != b:
            if any(abs(x) > 2e-13 for x, _ in xs):
                raise ValueError("Unexpected triplet mixing")
            continue
        if (dx, dy, a) in by_delta:
            raise ValueError("Duplicate hopping")
        by_delta[dx, dy, a] = [x for x, _ in xs]
    zero = [0.]*(order+1)
    out = {}
    for label, (dx, dy) in deltas.items():
        xs = by_delta.get((dx, dy, 0), zero)
        for i in range(3):
            other = by_delta.get((dx, dy, i), zero)
            if any(abs(x-y) > 2e-13 for x, y in zip(xs, other, strict=True)):
                raise ValueError(f"Triplet copies differ for {label}")
        out[label] = xs
    return out


def tensor_fit(grid, axes):
    """Apply the suite's univariate interpolation along each axis of a tensor grid."""
    for dim, nodes in enumerate(axes):
        updated = {}
        for idx in grid:
            if idx[dim] != 0:
                continue
            line = [idx[:dim] + (i,) + idx[dim+1:] for i in range(len(nodes))]
            updated.update(zip(line, monomials(nodes, [grid[k] for k in line]), strict=True))
        grid = updated
    return grid


def curve_point(row, actual, source, width=None, *, pade=None, **details):
    source = float(source)
    lo, hi = ((float(row["low"]), float(row["high"])) if width is None
              else (source - float(width), source + float(width)))
    require(math.isfinite(actual) and lo <= source <= hi, f"Invalid figure data {row}")
    point = dict(row, actual=actual, residual=actual-source, raw_inside=lo <= actual <= hi)
    if pade is not None:
        require(math.isfinite(pade), "Invalid Padé value")
        point.update(pade=pade, pade_residual=pade-source, pade_inside=lo <= pade <= hi)
    elif "pade_degrees" in details:
        point.update(pade="", pade_residual="", pade_inside="")
    return dict(point, **details)


def pade_estimate(row, c, x, source, width=None, *, interval=None):
    # Near-diagonal approximant using every available coefficient.
    import glc
    m = (len(c)-1)//2
    l = len(c)-1-m
    fit = glc.pade(c, l, m)
    pole = any(abs(z.imag) < 1e-8 and 0 < z.real <= (interval or x) for z in fit.poles)
    raw = math.fsum(a*x**i for i, a in enumerate(c))
    return curve_point(row, raw, source, width, pade=None if pole else fit.evaluate(x),
                       pade_degrees=f"[{l}/{m}]", pade_rejected_pole=pole)


def report_curve(filename, rows, meta, refs, baseline):
    require(len(rows) == len(refs) == len(baseline) == meta["points"], "Incomplete figure")
    changes = []
    for i, (ref, point, old) in enumerate(zip(refs, rows, baseline, strict=True), 1):
        require(ref.items() <= point.items() and int(old["row"]) == i,
                "Figure coordinates or source changed")
        # Source residuals and classifications were determined before reading this baseline.
        previous = float(old["actual"])
        point.update(previous_actual=previous, change=point["actual"]-previous)
        same = math.isclose(point["actual"], previous, rel_tol=2e-12, abs_tol=2e-12)
        for key in ("raw_inside", "pade_inside", "classification"):
            if key in old:
                same &= str(point[key]) == old[key]
        if old.get("pade"):
            same &= point["pade"] != "" and math.isclose(
                point["pade"], float(old["pade"]), rel_tol=2e-12, abs_tol=2e-12)
        elif "pade" in old:
            same &= point["pade"] == ""
        point["changed"] = not same
        if not same:
            changes.append(i)
    write_csv(filename, rows)
    for kind in ("raw_inside", "pade_inside"):
        if meta[kind] == "":
            continue
        count = sum(bool(r[kind]) for r in rows)
        print(f"{kind} {count}/{len(rows)} within graphical bounds (previously {meta[kind]}).")
        require(count == int(meta[kind]), f"Changed {kind} count")
    if changes:
        raise SystemExit(f"Figure regression in {len(changes)} rows, starting at {changes[0]}")


def dimension_series(series, polynomials, references):
    # Evaluate each printed dimension polynomial with rational arithmetic.
    source = {}
    for row in polynomials:
        eq, n = int(row["equation"]), int(row["power"])
        for e, d in series:
            if eq == e:
                key = e, d, n
                source[key] = source.get(key, 0) + Fraction(row["factor"])*d**int(row["dimension_power"])
    keys = {}
    for row in references:
        i = int(row["equation"]), int(row["dimension"]), int(row["power"])
        require(source[i] == Fraction(row["source"]), f"Polynomial disagrees with reference {i}")
        keys[i] = row["model"], row["observable"], i[2]
    rows, values = [], {}
    for (eq, d), coefficients in series.items():
        for n, actual in enumerate(coefficients):
            key = eq, d, n
            ref = source.get(key, Fraction(0))
            if key in keys:
                values[keys[key]] = actual
                scope = "graded"
            else:
                scope = "original" if key in source else "implicit zero"
                close(actual, float(ref), f"{scope} {key}", tol=2e-12)
            rows.append(dict(equation=eq, dimension=d, power=n, actual=actual,
                             reference=str(ref), residual=actual-float(ref), scope=scope))
    return values, rows


def thermal_polynomials(data, order, per_cell):
    """Recover all exchange powers at each beta order on the integer grid."""
    require(set(data) == {str(x) for x in range(order+1)}, "Incomplete exchange grid")
    grid = [data[str(x)] for x in range(order+1)]
    require(all(r["computed_order"] == order and r["arithmetic"] == "rational" for r in grid),
            "Unexpected thermal order or arithmetic")
    result = {}
    for obs in ("log_partition", "susceptibility"):
        cols = [coefficients(r, obs) for r in grid]
        for m in range(len(cols[0])):
            ys = [Fraction(col[m])*per_cell for col in cols]
            poly = monomials(range(order+1), ys)
            degree = m - (obs == "susceptibility")
            require(not any(poly[degree+1:]), f"Unexpected degree at {obs} power {m}")
            for n, value in enumerate(poly):
                result[obs, n, m] = value
    return result


def dimer_table(tables, data, order, scale, sites, chi_shift):
    """Resolve tabulated beta^k Z0^(-l) terms from exact per-spin thermal coefficients."""
    from math import factorial

    rows = tables
    grid = thermal_polynomials(data, order, sites)
    # Solve Z0 times the next inverse power = the previous one, Z0 = 1 + 3 exp(-beta).
    z = [Fraction(4)] + [Fraction(3*(-1)**k, factorial(k)) for k in range(1, order+1)]
    inverse = [[Fraction(1)] + [Fraction(0)]*order]
    for _ in range(max(int(r["l"]) for r in rows)):
        ys = []
        for m, c in enumerate(inverse[-1]):
            ys.append((c - sum(z[j]*ys[m-j] for j in range(1, m+1)))/z[0])
        inverse.append(ys)

    groups = {}
    for r in rows:
        group = r["observable"], int(r["n"])
        key = int(r["k"]), int(r["l"])
        cells = groups.setdefault(group, {})
        require(key not in cells, f"Duplicate table entry {group} {key}")
        cells[key] = int(r["integer"])

    checks, projected, resolved = {}, [], []
    for (obs, n), cells in sorted(groups.items()):
        shift = chi_shift if obs == "susceptibility" else 0
        stop = order - (obs == "susceptibility") - shift
        # Reduce the source basis against the GLC output. The printed integers
        # are used only for grading, never to pick a solution of a singular system.
        pivots = {}
        powers = []
        for m in range(stop+1):
            row = [inverse[l][m-k] if k <= m else Fraction(0) for k, l in cells]
            factor = scale(obs, n)
            actual = grid[obs, n, m+shift]
            ref = factor*sum(a*c for a, c in zip(row, cells.values()))
            row.append(actual/factor)
            for j, base in pivots.items():
                if row[j]:
                    row = [a-row[j]*b for a, b in zip(row, base)]
            pivot = next((j for j, x in enumerate(row[:-1]) if x), None)
            if pivot is not None:
                row = [a/row[pivot] for a in row]
                for j, base in pivots.items():
                    if base[pivot]:
                        pivots[j] = [a-base[pivot]*b for a, b in zip(base, row)]
                pivots[pivot] = row
            powers.append(dict(observable=obs, n=n, beta=m, actual=actual, reference=ref,
                               residual=actual-ref, independent=pivot is not None))
        full = len(pivots) == len(cells)
        for j, ((k, l), c) in enumerate(cells.items()):
            unique = j in pivots and sum(bool(a) for a in pivots[j][:-1]) == 1
            value = pivots[j][-1] if unique else ""
            resolved.append(dict(observable=obs, n=n, k=k, l=l, printed=c, recovered=value,
                                 rank=len(pivots), columns=len(cells), graded=full))
            if full:
                checks[f"{obs}_k{k}_l{l}", n] = (value, Fraction(c))
        for r in powers:
            # Never credit both the individual entries and their Taylor combinations.
            m = r["beta"]
            r["graded"] = not full and r["independent"] and m >= n + (obs == "susceptibility") - shift
            if r["graded"]:
                checks[f"{obs}_beta{m}", n] = (r["actual"], r["reference"])
            projected.append(r)
    for r in projected:
        require(r["residual"] == 0, f"Exact thermal disagreement {r}")
    for r in resolved:
        require(r["recovered"] in ("", r["printed"]), f"Exact source disagreement {r}")
    return checks, resolved, projected


def even_series_extension(rows, series, *, previous, order, published):
    """Check earlier even powers, grade new ones and retain later source values as untested."""
    for name, terms in series.items():
        for odd in vector(terms, order, name)[1::2]:
            close(odd, 0, f"Odd coefficient of {name}")

    expected = {(name, n) for name in series for n in range(0, published+1, 2)}
    require(len(rows) == len(expected) and len({r["model"] for r in rows}) == 1 and
            {(r["observable"], int(r["power"])) for r in rows} == expected, "Table coverage")
    values, records = {}, []
    for row in rows:
        name, n = row["observable"], int(row["power"])
        if n > order:
            records.append(dict(row, actual="", residual="", scope="untested"))
            continue
        actual = series[name][n]
        residual = actual - float(row["source"])
        if n <= previous:
            require(abs(residual) <= float(row["tolerance"]), f"Earlier coefficient {name} at {n}")
            scope = "earlier"
        else:
            values[row["model"], name, n] = actual
            scope = "new"
        records.append(dict(row, actual=actual, residual=residual, scope=scope))
    return values, records


def _bond_center_hoppings(data):
    """Index by bond orientation and twice the center-to-center displacement."""
    pair = data["pair_types"]
    axes = {(1, 0, 0): "h", (0, 1, 0): "v"}
    offsets = [tuple(p["relative"]) for p in pair]
    require(len(pair) == 2 and set(offsets) == set(axes), "Nearest-neighbor pair labels")
    swap = str.maketrans("hv", "vh")
    terms = {}
    for row in data["hamiltonian"]:
        a, b = offsets[row["row"]], offsets[row["column"]]
        i, j, k = [2*r+y-x for r, x, y in zip(row["displacement"], a, b, strict=True)]
        key = axes[a]+axes[b], i, j
        require(not k and key not in terms, "Repeated or nonplanar matrix element")
        real, imag = zip(*row["coefficients"], strict=True)
        for z in vector(imag, data["known_order"], "imaginary part"):
            close(z, 0, "Nonreal matrix element")
        terms[key] = vector(real, data["known_order"], "pair hopping")
    for (kind, i, j), c in terms.items():
        for n, z in enumerate(c):
            if n % 2:
                close(z, 0, "Odd power")
            if abs(z) > 2e-13:
                close(terms[kind[::-1], -i, -j][n], z, "Hermiticity")
                close(terms[kind, -i, j][n], z, "Reflection")
                close(terms[kind, i, -j][n], z, "Reflection")
                close(terms[kind.translate(swap), j, i][n], z, "Axis swap")
    return terms


def _pair_invariants(matrix, order, split):
    """Trace and squared pole splitting as Fourier polynomials at every momentum."""
    from collections import defaultdict

    polys = {kind: defaultdict(float) for kind in ("trace", "diff", "hv", "vh")}
    for (kind, i, j), c in matrix.items():
        for n, z in enumerate(c):
            if n > order or not z:
                continue
            key = n, i, j
            if kind in ("hh", "vv"):
                polys["trace"][key] += z
                polys["diff"][key] += z if kind == "hh" else -z
            else:
                polys[kind][key] += z
    # Both traceless parts start at 'split'. This adds that many known powers to the square.
    square = defaultdict(list)
    for a, b, factor in (("diff", "diff", 1), ("hv", "vh", 4)):
        for (n, x, y), z in polys[a].items():
            if not z:
                continue
            for (m, i, j), w in polys[b].items():
                if m+n <= order+split:
                    square[n+m, x+i, y+j].append(factor*z*w)
    return {"trace": dict(polys["trace"]), "split2": {k: math.fsum(v) for k, v in square.items()}}


def check_pair_table(appendix, data, split, *, direct_through):
    """Compare the real-space pair matrices and their basis-independent spectra."""
    from itertools import product

    order = data["known_order"]
    actual = _bond_center_hoppings(data)
    ref = {}
    hops = []
    for row in appendix:
        k, n = row["kind"], int(row["power"])
        x, y = (int(2*Fraction(row[t])) for t in ("x", "y"))
        targets = set()
        for i, j in product({x, -x}, {y, -y}):
            targets.add((k, i, j))
            targets.add(("vv" if k == "hh" else "vh", j, i))
        if n > order:
            hops.append(dict(row, glc="", residual="", comparison="untested"))
            continue
        expected = float(Fraction(row["source"]))
        for key in sorted(targets):
            ref.setdefault(key, [0.]*(order+1))[n] = expected
        c = actual.get((k, x, y), [0.]*(order+1))
        # A single explicit zero represents a whole vanishing series.
        value = max(c, key=abs) if row["entry"] == "zero series" else c[n]
        delta = value - expected
        state = "match" if abs(delta) <= 2e-12*(1+abs(expected)) else "different"
        hops.append(dict(row, glc=value, residual=delta, comparison=state))

    for key in set(ref) | set(actual):
        calc = actual.get(key, [0.]*(order+1))
        printed = ref.get(key, [0.]*(order+1))
        for n in range(direct_through+1):
            close(calc[n], printed[n], f"Pair hopping {key} at {n}", 2e-12)

    # Keep every harmonic, including those absent from the printed support.
    raw, published = (_pair_invariants(m, order, split) for m in (actual, ref))
    rows = []
    for label in raw:
        for key in sorted(set(raw[label]) | set(published[label])):
            n, i, j = key
            found = raw[label].get(key, 0.)
            expected = published[label].get(key, 0.)
            rows.append(dict(quantity=label, power=n, x2=i, y2=j, glc=found,
                             appendix=expected, residual=found-expected))
    for r in rows:
        close(r["glc"], r["appendix"], f"Pair invariant {r}", 2e-12)

    # Compare GLC's actual poles, allowing a single doubly degenerate energy.
    poles = []
    for point in data["momenta"]:
        q = point["q"]
        branches = [p["energy"] for p in point["poles"] for _ in range(p["multiplicity"])]
        require(len(branches) == 2, "Expected two bond orientations")
        lo, hi = [vector(c, order, "pole") for c in branches]
        for n in range(order+1):
            if n < split:
                close(lo[n], hi[n], "Premature splitting", 2e-12)
            trace = lo[n]+hi[n]
            diff = math.fsum((lo[k]-hi[k])*(lo[n+split-k]-hi[n+split-k])
                             for k in range(split, n+1))

            def projected(name, degree):
                return math.fsum(z*math.cos(math.pi*(i*q[0]+j*q[1]))
                                 for (m,i,j), z in published[name].items() if m == degree)

            trace_error = trace - projected("trace", n)
            square_error = diff - projected("split2", n+split)
            close(trace_error, 0, "Pair pole trace", 2e-11)
            close(square_error, 0, "Pair pole splitting", 2e-11)
            poles.append(dict(qx=q[0], qy=q[1], power=n, lower=lo[n], upper=hi[n],
                              trace_error=trace_error, square_power=n+split, square_error=square_error))
    return actual, ref, hops, rows, poles


def square_hoppings(data, entries, order, *, omitted=()):
    """Check directed one-particle amplitudes and sum the printed square orbits at Γ."""
    gap = vector(data["gap"], order, "Γ gap")
    orbits = {}
    for i, j, series in data["hopping"]:
        key = tuple(sorted((abs(i), abs(j)), reverse=True))
        group = orbits.setdefault(key, {})
        require((i, j) not in group, "Repeated offset")
        group[i, j] = vector(series, order, "hopping")
    for (x, y), group in orbits.items():
        expected = {(s*i, t*j) for i, j in [(x, y), (y, x)] for s in [-1, 1] for t in [-1, 1]}
        require(set(group) == expected, f"Missing square image of {(x, y)}")
        for coeff in group.values():
            for n, c in enumerate(coeff):
                close(c, group[x, y][n], "Symmetry")
                if n % 2:
                    close(c, 0, "Odd power")

    values, printed = {}, {}
    for row in entries:
        op, n = row["observable"], int(row["power"])
        if op == "gap":
            value = gap[n]
        elif op == "energy":
            value = vector(data["energy_per_site"], 10, "energy")[n]/2  # Two bonds per site.
        else:
            x, y = map(int, op[2:-1].split(","))
            value = orbits[x, y][x, y][n]
            printed[x, y, n] = Fraction(row["source"])
        values[row["model"], op, n] = value

    checks = []
    for n in range(order+1):
        close(math.fsum(g[x, y][n]*len(g) for (x, y), g in orbits.items()), gap[n], "Γ sum", 2e-12)
        for (x, y), g in orbits.items():
            if (x, y, n) not in printed and (x, y, n) not in omitted:
                close(g[x, y][n], 0, "Unlisted hopping")
        if n % 2:
            close(gap[n], 0, "Odd gap power")
            continue
        source = next(Fraction(r["source"]) for r in entries if r["observable"] == "gap" and int(r["power"]) == n)
        listed = sum(z*len(orbits[x, y]) for (x, y, k), z in printed.items() if k == n)
        delta = source - listed
        checks.append(dict(power=n, listed=str(listed), published_gap=str(source),
                           gap_minus_listed=str(delta), glc=gap[n]))
    return values, checks, orbits
