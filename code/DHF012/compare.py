import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "base-reference.csv": "085623deca33ff1e16ef77537773fa1656a00e577fad886249d3aea8476474c0",
    "base-table-V.csv": "5255702ca75a8bf64b947b6b03c6da31669e1e0e9ba578b253bd387158322d6d",
    "crossing-reference.csv": "78310a23fbaef3d305c7cedb7dd5aabf8c38728a2595752f091a949c642002f8",
    "plaquette-reference.csv": "d96ee6bc1516bd32e9bd1b8e1f11c68f1d3fb66d6b85538db65a0f38bde06a76",
    "singlet06-reference.csv": "c5ed1a0cfeb6d61aea48af12d4f3930f85879cbb0bfb204f32acdcae16ff09a9",
    "thermal-reference.csv": "aa5b02ecf8d2076c944606fa9f162747fef7b8d8c24afcf7316a87bc8279ff2e",
    "thermal-thermal.csv": "0f1c6013afdaa92ec2b196259e02f79084829fbc746ffb6c70980dd83a109bba"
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

def branches(result, points, **kwargs):
    import glc
    bands = glc.Result(result).band_branches(points, **kwargs)
    require(len(bands) == len(points), 'Incomplete momentum grid')
    for b, q in zip(bands, points):
        require(b['q'][:len(q)] == q and b['known_order'] == result['computed_order'], f'Missing band series at {q}')
    return bands

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def gamma(r, a, b, n, signs=(1, 1, 1)):
    z = sum((complex(*h['coefficients'][n]) * math.prod((s ** d for s, d in zip(signs, h['delta']))) for h in r['hopping'] if (h['a'], h['b']) == (a, b)))
    if not math.isfinite(abs(z)) or abs(z.imag) > 1e-11:
        raise ValueError('Non-real Fourier coefficient at a real high-symmetry point')
    return z.real

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def dispersion(triplet):
    """Table V and Fig. 14. Expand both eigenvalues at fixed momentum before summing."""
    terms = read_csv("base-table-V.csv")
    require(len({(r["power"], r["n"], r["m"]) for r in terms}) == len(terms) == 69, "Table V")
    # Unique points on (0,0) -> (π,0) -> (π,π) -> (0,0), spaced by π/12 per axis.
    path = [(i,0) for i in range(12)] + [(12,i) for i in range(12)] + [(i,i) for i in range(12,0,-1)]
    # Cell translations have dimer coordinates (1,1), (1,-1). The half shifts fix singlet signs.
    grid = [[.5+(i+j)/24, .5+(i-j)/24] for i,j in path]
    rows, sums = [], []
    for (i,j), band in zip(path, branches(triplet, grid), strict=True):
        x,y = math.pi*i/12, math.pi*j/12
        lo,hi = [band["branches"][b]["energy"] for b in (0,-1)]
        require(len(lo) == len(hi) == 8, "Seventh-order branches")
        ref, tol = [0.]*8, [2e-12]*8
        for r in terms:
            k,n,m = (int(r[c]) for c in ("power","n","m"))
            a = (math.cos(n*x)*math.cos(m*y)+math.cos(m*x)*math.cos(n*y))/2
            ref[k] += a*float(r["source"])
            tol[k] += abs(a)*float(r["tolerance"])
        # Keep the same branch through all powers, even at a leading-order degeneracy.
        good = [True,True]
        failure = ""
        for k in range(8):
            for b,v in enumerate((lo,hi)):
                good[b] &= abs(v[k]-ref[k]) <= tol[k]
            if not any(good) and failure == "":
                failure = k
            rows.append(dict(qx_pi=i/12, qy_pi=j/12, power=k, reference=ref[k], minus=lo[k],
                             plus=hi[k], allowance=tol[k], minus_through_k=good[0], plus_through_k=good[1]))
        for r in range(1,8):
            z = r/10
            def total(a):
                return math.fsum(v*z**k for k,v in enumerate(a))
            sums.append(dict(qx_pi=i/12, qy_pi=j/12, ratio=z, order=7, reference=total(ref),
                             minus=total(lo), plus=total(hi), allowance=total(tol), first_difference=failure))
    write_csv("dispersion.csv", rows)
    write_csv("direct-sums.csv", sums)


def check_base():
    """Eq. (10) and the two triplet energies."""
    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    energy, triplet = data["energy"], data["triplet"]
    require((energy["computed_order"], triplet["computed_order"]) == (9, 7), "Dimer orders")
    e = coefficients(energy, "energy")
    for x, y in zip(e[:8], coefficients(triplet, "energy"), strict=True):
        close(x, y, "Shared energy coefficients")
    close(e[1], 0, "Linear term")
    values = {("dimer", "energy_per_site", k): x for k, x in enumerate(e) if k != 1}
    dispersion(triplet)
    references = read_csv("base-reference.csv")
    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("base-comparison.csv", comparisons)

check_base()

def check_crossing():
    """Compare the new plaquette terms. Lower powers guard against a changed model."""
    import json
    import glc

    with open("result.json") as f:
        result = glc.Result(json.load(f)['crossing']["0.5"])
    require(result["computed_order"] == 6, "Expected the sixth-order plaquette expansion")

    # Spin multiplicity distinguishes the singlet at Γ and the triplet at (π, π).
    series = {}
    for name, q, size in [("singlet", [0, 0], 1), ("triplet", [0.5, 0.5], 3)]:
        branch, = [b for b in result.branches(q) if b.multiplicity == size]
        series[name] = branch.energy.coefficients
        require(len(series[name]) == 7, "Missing power")

    prefix = [r for r in read_csv("plaquette-reference.csv") if r["model"] == "plaquette_0.5"]
    require(len(prefix) == 6 * len(series), "Incomplete prefix")
    for row in prefix:
        n = int(row["power"])
        x = series[row["observable"]][n]
        require(abs(x - float(row["source"])) <= float(row["tolerance"]), "Lower source term")

    references = read_csv("crossing-reference.csv")
    values = {("plaquette_0.5", name, 6): terms[6] for name, terms in series.items()}
    assert len(values) == len(references)
    rows = []
    for row in references:
        actual = values[key(row)]
        delta = actual - float(row["source"])
        status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
        rows.append(dict(row, actual=actual, residual=delta, status=status))
    write_csv("crossing-comparison.csv", rows)

check_crossing()

def check_plaquette():
    """Plaquette gaps.
    Tables III and IV, pp. 11382–11383.
    """
    import json


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["plaquette"]

    values = {}
    require(set(data) == {"0.1", "0.3", "0.5", "0.7", "0.9"}, "Plaquette grids")
    for gamma, result in data.items():
        require(result["computed_order"] == 5, "Fifth order required")
        # Energy ordering changes at γ=1/2. Identify each spin by multiplicity.
        center, corner = branches(result, [[0, 0], [0.5, 0.5]])
        for observable, point, size in (("triplet", corner, 3), ("singlet", center, 1)):
            if (observable, gamma) in (("triplet", "0.9"), ("singlet", "0.1")):
                continue
            (branch,) = [b for b in point["branches"] if b["multiplicity"] == size]
            for n, term in enumerate(branch["energy"]):
                values[f"plaquette_{gamma}", observable, n] = term

    references = read_csv("plaquette-reference.csv")
    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("plaquette-comparison.csv", comparisons)

check_plaquette()

def check_singlet06():
    """Compare the new plaquette terms. Lower powers guard against a changed model."""
    import json
    import glc

    with open("result.json") as f:
        result = glc.Result(json.load(f)['singlet06'])
    require(result["computed_order"] == 6, "Expected the sixth-order plaquette expansion")

    # The only retained level is the singlet at Γ.
    singlet, = result.branches([0, 0])
    require(singlet.multiplicity == 1, "Expected the singlet")
    series = {"singlet": singlet.energy.coefficients}
    require(len(series["singlet"]) == 7, "Missing power")

    prefix = [r for r in read_csv("plaquette-reference.csv") if r["model"] == "plaquette_0.9"]
    require(len(prefix) == 6 * len(series), "Incomplete prefix")
    for row in prefix:
        n = int(row["power"])
        x = series[row["observable"]][n]
        require(abs(x - float(row["source"])) <= float(row["tolerance"]), "Lower source term")

    references = read_csv("singlet06-reference.csv")
    values = {("plaquette_0.9", name, 6): terms[6] for name, terms in series.items()}
    assert len(values) == len(references)
    rows = []
    for row in references:
        actual = values[key(row)]
        delta = actual - float(row["source"])
        status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
        rows.append(dict(row, actual=actual, residual=delta, status=status))
    write_csv("singlet06-comparison.csv", rows)

check_singlet06()

def check_thermal():
    """Recover each printed susceptibility monomial from GLC's exact field response."""
    import json
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["thermal"]
    thermal_rows = read_csv("thermal-thermal.csv")

    values, detail = {}, []
    require(len(data) == 21, "Unexpected number of exchange directions")
    for table, degree, end in [("I", 10, 14), ("II", 7, 10)]:
        grid = {}
        for key, result in data.items():
            tag, a, b = key.split(":")
            if tag != table:
                continue
            a, b = int(a), int(b)
            require(result["computed_order"] == (degree if a*b else end)+2, key)
            grid[a, b] = [Fraction(x) for x in coefficients(result, "susceptibility")]
        require(len(grid) == degree+2, table)
        terms = {}
        for m in range(end+1):
            # χ = β Σ a[n,m] (βA)^(m-n) (βB)^n. The B-only axis fixes a[m,m].
            top = grid[0, 1][m+1]
            if m <= degree:
                pairs = sorted((Fraction(b, a), (xs[m+1]-top*b**m)/a**m)
                               for (a, b), xs in grid.items() if a)
                poly = [top]
                if m:
                    nodes, ys = zip(*pairs[:m])
                    poly = monomials(nodes, ys)+poly
                for (a, b), xs in grid.items():
                    require(sum(c*a**(m-n)*b**n for n, c in enumerate(poly)) == xs[m+1],
                            ("Unused direction", table, a, b, m))
                for n, x in enumerate(poly):
                    terms[m, n] = x
            else:
                terms[m, 0], terms[m, m] = grid[1, 0][m+1], top
        for r in thermal_rows:
            if r["table"] != table:
                continue
            m, n = int(r["m"]), int(r["n"])
            x = terms.pop((m, n), None)
            if x is not None:
                values["table_"+table, f"a_{n}", m] = float(x)
            detail.append(dict(**r, exact="" if x is None else str(x),
                               residual="" if x is None else float(x-Fraction(r["source"])),
                               status="deferred" if x is None else
                               "match" if abs(x-Fraction(r["source"])) <= Fraction(r["tolerance"]) else "disputed"))
        # Table I has one blank exponent at degree four. Compare only explicit source keys.
    require(len(detail) == 178 and sum(r["status"] == "match" for r in detail) == 108,
            "Recheck thermal coefficients against exact decimal intervals")
    write_csv("thermal.csv", detail)

    references = read_csv("thermal-reference.csv")
    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("thermal-comparison.csv", comparisons)

check_thermal()
