import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "base-reference.csv": "c2cd749bc1d156a389560bd236dd5e08faf7f8f844c867a9bf1cd65f6e249abc",
    "cubic-controls.csv": "bd780f4c3d8a0604036b04643b446ec05e4f5e4c5aef35b714adc7b7f51c3157",
    "cubic-polynomials.csv": "a7d252838b352cc7aea4596b6628b506cbbda74bf23775ce1a11d8e37c24597e",
    "cubic-reference.csv": "51d642fdc48dec0d6f760984cccb8b5d2f710fe5db227369599dba432a8e2507",
    "dimers-polynomials.csv": "aa347375f5efb77c1b72efb4e5a7721efad73d7b42507c1bffccd8ade8e3dbf8",
    "dimers-reference.csv": "d168b000bebb4afa2ec993721c7e76f25b8ff815d4a3f5dd23859f0276cfb50e",
    "ising-polynomials.csv": "9409b6d9a283be5d1eb0546123597b312abb43ab0ac9915a825757def3b94fd8",
    "ising-reference.csv": "f0c7b9af8a157ba9832517b7e6759b386c44f38f482a9929088562280ebc9196",
    "triplet-polynomials.csv": "7e024649c75ba75e89a429cb243d1336bbbf3086b903dca9317b0e033cbf5129",
    "triplet-reference.csv": "91f441c8cd832df08fe8c58c95a2b6e5650d820cb8c55916196f43bcf8d945cd"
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


def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def dimension_series(series, polynomials, references):
    source = {}
    for row in polynomials:
        eq, n = (int(row['equation']), int(row['power']))
        for e, d in series:
            if eq == e:
                key = (e, d, n)
                source[key] = source.get(key, 0) + Fraction(row['factor']) * d ** int(row['dimension_power'])
    keys = {}
    for row in references:
        i = (int(row['equation']), int(row['dimension']), int(row['power']))
        require(source[i] == Fraction(row['source']), f'Polynomial disagrees with reference {i}')
        keys[i] = (row['model'], row['observable'], i[2])
    rows, values = ([], {})
    for (eq, d), coefficients in series.items():
        for n, actual in enumerate(coefficients):
            key = (eq, d, n)
            ref = source.get(key, Fraction(0))
            if key in keys:
                values[keys[key]] = actual
                scope = 'graded'
            else:
                scope = 'original' if key in source else 'implicit zero'
                close(actual, float(ref), f'{scope} {key}', tol=2e-12)
            rows.append(dict(equation=eq, dimension=d, power=n, actual=actual, reference=str(ref), residual=actual - float(ref), scope=scope))
    return (values, rows)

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
    """Eqs. (3), (11) and (15) for the square lattice.
    The paper uses energy per spin in h and a gap in 2h.
    """
    import json
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    energy = vector(data["energy"], 8, "energy")
    gap = vector(data["gap"], 8, "gap")
    values = {("tfim_square", "energy", n): energy[n] for n in range(0, 9, 2)}
    # The original fixture stops at six. The ising subfolder checks through nine.
    values.update({("tfim_square", "gap/2h", n): gap[n] / 2 for n in range(7)})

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

def check_cubic():
    """Simple cubic Heisenberg dimers."""
    import json
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["cubic"]
    references = read_csv("cubic-reference.csv")

    e = vector(data["energy"], 9, "Energy per dimer")
    polynomials = read_csv("cubic-polynomials.csv")
    values, rows = dimension_series({(10, 3): e}, polynomials, references)

    printed = {int(r["power"]): float(Fraction(r["source"])) for r in references}
    rows = []
    for r in read_csv("cubic-controls.csv"):
        n = int(r["power"])
        point, edge, face, cube, ring6, ring8, e1, e2 = (
            float(r[k]) for k in ("point", "edge", "face", "cube", "ring6", "ring8", "bulk1", "bulk2"))
        # A vacuum contribution touching three axes fits one unit cube through order 7.
        open_box = cube - 6*face + 12*edge - 8*point
        three_axes = e[n] - 3*e2 + 3*e1 - point
        close(open_box, three_axes, f"Open cube versus bulk at order {n}")
        # Subtract local contributions using an eight-rung ladder with no winding at n <= 7.
        loop = ring6 - 6*ring8/8
        close(ring8/8, e1, "Eight-rung ring versus infinite ladder")
        diff = printed.get(n, 0) - e[n]
        rows.append(dict(power=n, bulk_three_axes=three_axes, open_cube=open_box,
                         printed_three_axes=three_axes+diff, printed_minus_bulk=diff,
                         ring_weight=loop, ratio=diff/loop if n in (6, 7) else ""))
    require(len(rows) == 8, "Expected box checks through order seven")
    write_csv("cube.csv", rows)

    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("cubic-comparison.csv", comparisons)

check_cubic()

def check_dimers():
    """Ladder and square bilayer through ninth order.
    Eqs. (10) and (14), d = 1 and 2.
    """
    import json
    from fractions import Fraction



    def triplet(result, order):
        (branch,) = result["triplet"]
        require(
            branch["multiplicity"] == 3 and branch["splitting_order"] is None,
            "The three triplet components should stay degenerate",
        )
        return vector(branch["energy"], order, "Triplet gap")


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["dimers"]

    series = {}
    for d in (1, 2):
        result = data[str(d)]
        series[10, d] = vector(result["energy"], 9, "Energy per dimer")
        series[14, d] = triplet(result, 9)

    polynomials = read_csv("dimers-polynomials.csv")
    references = read_csv("dimers-reference.csv")
    values, rows = dimension_series(series, polynomials, references)

    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("dimers-comparison.csv", comparisons)

check_dimers()

def check_ising():
    """Transverse-field Ising model in one to three dimensions.
    Eqs. (11) and (15), d = 1, 2 and 3.
    """
    import json
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["ising"]

    series = {}
    for d in (1, 2, 3):
        result = data[str(d)]
        for equation, key in [(11, "energy"), (15, "gap")]:
            # Both equations divide the physical energy by 2h. Here h = 1.
            series[equation, d] = [x / 2 for x in vector(result[key], 9, key)]

    polynomials = read_csv("ising-polynomials.csv")
    references = read_csv("ising-reference.csv")
    values, rows = dimension_series(series, polynomials, references)

    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("ising-comparison.csv", comparisons)

check_ising()

def check_triplet():
    """Triplet gap on the simple cubic dimer lattice.
    Eq. (14), d = 3.
    """
    import json
    from fractions import Fraction



    def triplet(result, order):
        (branch,) = result["triplet"]
        require(
            branch["multiplicity"] == 3 and branch["splitting_order"] is None,
            "The three triplet components should stay degenerate",
        )
        return vector(branch["energy"], order, "Triplet gap")


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["triplet"]

    series = {(14, 3): triplet(data, 8)}

    polynomials = read_csv("triplet-polynomials.csv")
    references = read_csv("triplet-reference.csv")
    values, rows = dimension_series(series, polynomials, references)

    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("triplet-comparison.csv", comparisons)

check_triplet()
