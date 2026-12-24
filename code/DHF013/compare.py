import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "base-reference.csv": "dfc659c5ff0d5ed0729f117f3dc8d8514893e93fa4c427e8721a339177930b8b",
    "thermal-reference.csv": "ad887ed6a2307df5ca987b6cef60b8a423046435c7a589b20f8bf1c3b04238ab",
    "thermal-tables.csv": "2e0219489b7e681d04a44ad1c0aa04b810d4373c8a88d9206144c3a8b80e8aba",
    "triplet-reference.csv": "50480302e8d7247fa3da10949a9cdd5afdc18b821ece0c9527ff7bdf800bb038",
    "triplet-table-I.csv": "3a622ae6939a971162937b493cb2d62e110c3d7429bb33d70ac6f4f44a0376af"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or not all(v and v.strip() for v in row.values()) for row in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items()
                         if k not in {"source", "reference", "value", "printed", "integer", "factor"})
                  for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


def basis(nodes):
    out = [[Fraction(1)]]
    for x in nodes[:-1]:
        p = out[-1]
        out.append([a - Fraction(x) * b for a, b in zip([Fraction(0)] + p, p + [Fraction(0)], strict=True)])
    return out

def newton(nodes, values):
    """Newton divided differences, retaining exact ratios of the returned floats."""
    terms = list(map(Fraction, values))
    if len(nodes) < len(terms):
        raise ValueError('Insufficient interpolation nodes')
    for step in range(1, len(terms)):
        for j in range(len(terms) - 1, step - 1, -1):
            terms[j] = (terms[j] - terms[j - 1]) / (Fraction(nodes[j]) - Fraction(nodes[j - step]))
    return terms

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def thermal_polynomials(data, order, per_cell):
    """Recover all exchange powers at each beta order on the integer grid."""
    require(set(data) == {str(x) for x in range(order + 1)}, 'Incomplete exchange grid')
    grid = [data[str(x)] for x in range(order + 1)]
    require(all((r['computed_order'] == order and r['arithmetic'] == 'rational' for r in grid)), 'Unexpected thermal order or arithmetic')
    result = {}
    for obs in ('log_partition', 'susceptibility'):
        cols = [coefficients(r, obs) for r in grid]
        for m in range(len(cols[0])):
            ys = [Fraction(col[m]) * per_cell for col in cols]
            poly = monomials(range(order + 1), ys)
            degree = m - (obs == 'susceptibility')
            require(not any(poly[degree + 1:]), f'Unexpected degree at {obs} power {m}')
            for n, value in enumerate(poly):
                result[obs, n, m] = value
    return result

def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def dimer_table(tables, data, order, scale, sites, chi_shift):
    """Resolve tabulated beta^k Z0^(-l) terms from exact per-spin thermal coefficients."""
    from math import factorial
    rows = tables
    grid = thermal_polynomials(data, order, sites)
    z = [Fraction(4)] + [Fraction(3 * (-1) ** k, factorial(k)) for k in range(1, order + 1)]
    inverse = [[Fraction(1)] + [Fraction(0)] * order]
    for _ in range(max((int(r['l']) for r in rows))):
        ys = []
        for m, c in enumerate(inverse[-1]):
            ys.append((c - sum((z[j] * ys[m - j] for j in range(1, m + 1)))) / z[0])
        inverse.append(ys)
    groups = {}
    for r in rows:
        group = (r['observable'], int(r['n']))
        key = (int(r['k']), int(r['l']))
        cells = groups.setdefault(group, {})
        require(key not in cells, f'Duplicate table entry {group} {key}')
        cells[key] = int(r['integer'])
    checks, projected, resolved = ({}, [], [])
    for (obs, n), cells in sorted(groups.items()):
        shift = chi_shift if obs == 'susceptibility' else 0
        stop = order - (obs == 'susceptibility') - shift
        pivots = {}
        powers = []
        for m in range(stop + 1):
            row = [inverse[l][m - k] if k <= m else Fraction(0) for k, l in cells]
            factor = scale(obs, n)
            actual = grid[obs, n, m + shift]
            ref = factor * sum((a * c for a, c in zip(row, cells.values())))
            row.append(actual / factor)
            for j, base in pivots.items():
                if row[j]:
                    row = [a - row[j] * b for a, b in zip(row, base)]
            pivot = next((j for j, x in enumerate(row[:-1]) if x), None)
            if pivot is not None:
                row = [a / row[pivot] for a in row]
                for j, base in pivots.items():
                    if base[pivot]:
                        pivots[j] = [a - base[pivot] * b for a, b in zip(base, row)]
                pivots[pivot] = row
            powers.append(dict(observable=obs, n=n, beta=m, actual=actual, reference=ref, residual=actual - ref, independent=pivot is not None))
        full = len(pivots) == len(cells)
        for j, ((k, l), c) in enumerate(cells.items()):
            unique = j in pivots and sum((bool(a) for a in pivots[j][:-1])) == 1
            value = pivots[j][-1] if unique else ''
            resolved.append(dict(observable=obs, n=n, k=k, l=l, printed=c, recovered=value, rank=len(pivots), columns=len(cells), graded=full))
            if full:
                checks[f'{obs}_k{k}_l{l}', n] = (value, Fraction(c))
        for r in powers:
            m = r['beta']
            r['graded'] = not full and r['independent'] and (m >= n + (obs == 'susceptibility') - shift)
            if r['graded']:
                checks[f'{obs}_beta{m}', n] = (r['actual'], r['reference'])
            projected.append(r)
    for r in projected:
        require(r['residual'] == 0, f'Exact thermal disagreement {r}')
    for r in resolved:
        require(r['recovered'] in ('', r['printed']), f'Exact source disagreement {r}')
    return (checks, resolved, projected)

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_base():
    """Table II. Ordered energy and moment for four edge-to-dimer exchange ratios."""
    import json
    from fractions import Fraction as F



    def references(data):
        refs = {}
        for i, ratio in enumerate(data["ratios"]):
            model = f"orthogonal_x_{i}"
            for label in ("energy", "observable"):
                table = data[label]
                for n in range(10):
                    refs[model, label, n] = F(table[n][i])
        return refs


    def compare(result):
        with open("base-source.json", encoding="utf-8") as stream:
            data = json.load(stream)["data"]
        refs = references(data)
        require(len(refs) == 80, "Incomplete source data")
        reference_rows = read_csv("base-reference.csv")
        for row in reference_rows:
            key = row["model"], row["observable"], int(row["power"])
            require(refs[key] == F(row["source"]), f"Source conversion changed for {key}")

        values = {}
        require(set(result) == set(map(str, data["ratios"])), "Wrong coupling ratios")
        for i, ratio in enumerate(data["ratios"]):
            model = f"orthogonal_x_{i}"
            for name, label in (("energy", "energy"), ("moment", "observable")):
                xs = vector(result[str(ratio)][name], 9, f"{model} {label}")
                for n, value in enumerate(xs):
                    values[model, label, n] = value


        assert len(values) == len(reference_rows)

        comparisons = []
        for row in reference_rows:
            actual = values[row["model"], row["observable"], int(row["power"])]
            source = float(F(row["source"]))
            residual = actual - source
            tolerance = float(row["tolerance"])
            status = "match" if abs(residual) <= tolerance else "mismatch"
            comparisons.append(dict(row, actual=actual, residual=residual, status=status))

        write_csv("base-comparison.csv", comparisons)


    with open("result.json", encoding="utf-8") as stream:
        result = json.load(stream)["base"]
    compare(result)

check_base()

def check_thermal():
    """Recover the printed dimer coefficients that the thermal series determines uniquely."""
    import json
    from fractions import Fraction
    from math import factorial



    def scale(obs, n):
        # Equation (15) has the same prefactor for both tables, per spin.
        return Fraction(1, 12**(n+1) * factorial(n))


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["thermal"]
    references = read_csv("thermal-reference.csv")

    # Per spin, using T chi, hence the one-power shift.
    tables = read_csv("thermal-tables.csv")
    checks, resolved, projected = dimer_table(tables, data, order=10, scale=scale, sites=1, chi_shift=1)
    write_csv("entries.csv", resolved)
    write_csv("projections.csv", projected)

    results = {("orthogonal_dimers", obs, n): pair for (obs, n), pair in checks.items()}

    for row in references:
        key = row["model"], row["observable"], int(row["power"])
        require(results[key][1] == Fraction(row["source"]), f"Source conversion changed at {key}")
    values = {key: actual for key, (actual, _) in results.items()}

    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = Fraction(row["source"])
        residual = actual - source
        tolerance = Fraction(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("thermal-comparison.csv", comparisons)

check_thermal()

def check_triplet():
    """Compare Table I as real-space hoppings, then test its interpretation as a dispersion."""
    import json
    from decimal import Decimal
    from math import cos, hypot, tau



    def check_dispersion(data, table):
        # The cell vectors (1,1), (-1,1) turn (u,v) in cycles per dimer into (u+v,v-u).
        grid = [(i/16, j/16) for i in range(9) for j in range(9-i)]
        bands = branches(data, [[u+v, v-u] for u, v in grid])
        rows = []
        for (u, v), band in zip(grid, bands):
            modes = band["branches"]
            require([b["multiplicity"] for b in modes] in ([6], [3, 3]), "Expected two triplets")
            for k in range(11):
                # Evaluate the published coefficients only. GLC supplies both actual bands.
                h = rotated = cross = error = 0.
                for (power, m, n), text in table.items():
                    if power != k:
                        continue
                    a = float(text)
                    error += 0.5 * 10**Decimal(text).as_tuple().exponent
                    if (m+n) % 2:
                        cross += a*cos(tau*(m*u+n*v))
                    else:
                        h += a*cos(tau*(m*u+n*v))
                        rotated += a*cos(tau*(m*v-n*u))
                # Table I gives h + cross. Eq. (29) of Knetter et al. retains
                # the other dimer orientation and its coupling to the first.
                center, radius = (h+rotated)/2, hypot((h-rotated)/2, cross)
                low, high = sorted((modes[0]["energy"][k], modes[-1]["energy"][k]))
                limit = error + 2e-13
                single = min(abs(h+cross-low), abs(h+cross-high))
                both = max(abs(center-radius-low), abs(center+radius-high))
                require(both <= limit, f"Two-branch formula at {(u,v,k)}")
                if k < 10:
                    require(single <= limit and abs(high-low) < 2e-13, f"Early splitting at {(u,v,k)}")
                else:
                    rows.append(dict(u=u, v=v, power=k, table_sum=h+cross, lower=low, upper=high,
                                     nearest_residual=single, tolerance=limit, single_agrees=single <= limit,
                                     two_branch_low=center-radius, two_branch_high=center+radius,
                                     max_branch_residual=both))
        return rows


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["triplet"]
    references = read_csv("triplet-reference.csv")

    require(data["computed_order"] == 10, "Expected order ten")
    table = {(int(r["power"]), int(r["m"]), int(r["n"])): r["source"]
             for r in read_csv("triplet-table-I.csv")}
    require(len(table) == 87, "Table I changed")
    flavors = data["excitation_flavors"]
    require([a["site_index"] for a in flavors] == [0, 0, 0, 1, 1, 1], "Two triplets expected")
    # Start on the horizontal dimer at the origin. The other centre is at (1,0).
    hops = {}
    for h in data["hopping"]:
        a, b = h["a"], h["b"]
        if a >= 3:
            continue
        i, j, z = h["delta"]
        m, n = i-j+flavors[b]["site_index"], i+j
        require(z == 0, "Nonplanar displacement")
        results = [complex(*x) for x in h["coefficients"]]
        if a != b % 3:
            require(max(map(abs, results)) < 2e-13, "Triplet mixing")
            continue
        require((a, m, n) not in hops, "Duplicate hopping")
        hops[a, m, n] = results

    results = {}
    for (k, m, n), text in table.items():
        if k > 10:
            continue
        # The table joins the two opposite translations into one cosine.
        x = hops[0, m, n][k].real
        for a in range(3):
            for sign in (-1, 1):
                require(abs(hops[a, sign*m, sign*n][k]-x) < 2e-13, "Spin or inversion disagreement")
        results["orthogonal_dimers", f"cos_{n}_{m}", k] = (x if m == n == 0 else 2*x), text
    for (_, m, n), series in hops.items():
        for k, c in enumerate(series):
            if (k, m, n) not in table and (k, -m, -n) not in table:
                require(abs(c) < 2e-13, f"Unlisted hopping at {(k,m,n)}")

    rows = check_dispersion(data, table)
    write_csv("dispersion.csv", rows)


    for row in references:
        key = row["model"], row["observable"], int(row["power"])
        require(row["source"] == results[key][1], "Table I transcription")
    values = {key: actual for key, (actual, _) in results.items()}

    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("triplet-comparison.csv", comparisons)
    print(sum(not r["single_agrees"] for r in rows), "scalar dispersion misses out of", len(rows))

check_triplet()
