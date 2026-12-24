import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "a5b872327748a575e146f4ed246bf744a68880c27458888a571767c7201744f9",
    "chain-reference.csv": "a70edbf390e3f3fb81b98e543e469d528285b1b61b336bf1a392cbcd3b867083",
    "cubic-reference.csv": "908597ebfda4df7d257fe7753ac9dab6d7d7c45f8769677cc63d10775501a80e",
    "honeycomb-reference.csv": "df4a0b8e1b75f0d43f8320c0bba80283f2ee6997d04a88aee6927b98e5d6c5e9",
    "kagome-reference.csv": "efe0c88a708c35e3e10a1dd54a71667f34eaf068ff9a5e018202c1c7b0805cdd",
    "planes-reference.csv": "ff6e65a2057f79dd3e50601edda15253b80f0475bb1b59e779115ab18a99eb3f",
    "pyrochlore-reference.csv": "9476df583995996eb553816f391343723ee0836739af92d276304dc47a0368da",
    "square-reference.csv": "bded73a9a15d20f3e56fb7f30a04b19799a0510d3311a5379b553e6edbe76b57",
    "square14-reference.csv": "d1901eaee45fa899e557ebe1e4dcc05291dfa5363cb973cde62208c3184900be",
    "triangle-printed.csv": "9f113af5e067158b6eaf0259a4091e3137f5f22946a888c6402ce1b38cb6a3b9",
    "triangle-reference.csv": "1b2dd1ac9a3d2ef39abb81ceb438f3baff74be921ec88c1ddaf08a7ec16ae7fb"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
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

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def coefficients(r, obs):
    s = r['series'][obs + '_per_site']
    derivative = r['backend'] == 'high_temperature' and obs in ('energy', 'observable', 'susceptibility')
    order = r['computed_order'] - derivative
    if s['known_order'] != order or len(s['coefficients']) != order + 1:
        raise ValueError(f'Missing powers of {obs}')
    return s['coefficients']

def grid_value(data, model, obs, n):
    nodes = (0, 1, -1, 0.5, -0.5, 0.875, -0.875, 0.25, -0.25, 0.75, -0.75)
    if model == 'grid_tri':
        nodes = (*nodes[:9], 2, -2, 4)
    m = int(obs.split('^')[1])
    chi = obs.startswith('Tchi')
    key = 'susceptibility' if chi else 'heat_capacity_over_kB'
    if model in ('grid_af1', 'grid_af2') and n > 6:
        require(m in (0, n), 'Only endpoint monomials available')
        return coefficients(data[model + ('_j1' if not m else '_j2')], key)[n + 1]
    samples = [coefficients(data[f'{model}_{i}'], key)[n + int(chi)] for i in range(n + 1)]
    return monomials(nodes, samples)[m]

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

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def check_base():
    """Author archive, Ref. 30. Constant and quadratic terms in θ.
    Recover coupling monomials by interpolation and read direct per-spin coefficients.
    """
    import json


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    with open("base-source.json", encoding="utf-8") as stream:
        metadata = json.load(stream)
    orders = metadata["orders"]
    require(set(data) == set(orders), "Missing or unexpected calculations")
    for model, order in orders.items():
        require(data[model]["computed_order"] == order, f"Wrong order for {model}")

    references = read_csv("base-reference.csv")
    keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
    values = {}
    for key in keys:
        model, obs, n = key
        if model.startswith("grid_"):
            values[key] = grid_value(data, model, obs, n)
        else:
            values[key] = coefficients(data[model], obs)[n]

    assert len(references)

    comparisons = []
    for row in references:
        actual = float(values[row["model"], row["observable"], int(row["power"])])
        source = float(row["source"])
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("base-comparison.csv", comparisons)


check_base()

def check_chain():
    """Compare the quadratic field series of Ref. 30 to the uniform chain response."""
    import json
    from fractions import Fraction as F
    from math import factorial


    with open("result.json") as f:
        chi = [F(v) for v in json.load(f)["chain"]]
    with open("chain-source.json") as f:
        source = json.load(f)

    require(len(chi) == 20 and chi[:2] == [0, F(1, 4)], "Order or Curie law")
    values, printed = {}, {}
    for n in range(2, 20):
        m = n - 1
        y = F(source["raw"][1][m], 2*(-4)**m*factorial(m))
        if n <= 14:
            require(y == chi[n], f"Earlier term changed at {n}")
        else:
            k = ("heisenberg_chain", "susceptibility", n)
            values[k], printed[k] = chi[n], y

    targets_csv = read_csv("chain-reference.csv")
    assert len(targets_csv)
    comparisons = []
    for row in targets_csv:
        k = key(row)
        expected = F(row["source"])
        require(expected == printed[k] and F(row["tolerance"]) == 0, f"Source mismatch at {k}")
        delta = values[k] - expected
        comparisons.append(dict(row, exact=str(values[k]), actual=float(values[k]), residual=float(delta),
                                status="match" if not delta else "mismatch"))
    write_csv("chain-comparison.csv", comparisons)


check_chain()

def check_cubic():
    """Compare the GLC series with the local source transcription."""
    import json
    from fractions import Fraction as F
    from math import factorial

    with open("result.json") as f:
        data = json.load(f)["cubic"]
    values, printed = {}, {}
    with open("cubic-source.json") as f:
        source = json.load(f)["data"]

    runs = data
    orders = {"SC": 11, "BCC": 10, "FCC": 9}
    models = {"SC": "sc_1_uniform", "BCC": "bcc_1_uniform", "FCC": "fcc"}
    require(set(runs) == set(orders), "Lattice list changed")
    for lat, order in orders.items():
        series = runs[lat]
        C, log_z, chi = [list(map(F, series[k])) for k in ("C", "log_z", "chi")]
        require(len(C) == len(log_z) == order+1 and len(chi) == order, "Incomplete series")
        require(chi[1] == F(1,4), "Spin-½ Curie constant")
        raw = source[lat]["raw"]
        sites = source[lat]["nsites"]
        for n in range(2, order+1):
            require(C[n] == n*(n-1)*log_z[n], "Heat capacity and log Z disagree")
            m = n-1  # χ carries one more power of β than Tχ.
            heat = F(raw[0][n]*n*(n-1), sites*(-4)**n*factorial(n))
            terms = [("heat_capacity_over_kB", n, C[n], heat)]
            if m >= 2:
                x = F(raw[1][m-1], 2*sites*(-4)**(m-1)*factorial(m-1))
                terms.append(("susceptibility", m, chi[m], x))
            for observable, power, result, target in terms:
                k = models[lat], observable, power
                if n < 8:
                    require(result == target, f"Lower-order control changed for {k}")
                else:
                    values[k], printed[k] = result, target

    targets = read_csv("cubic-reference.csv")
    assert len(targets)
    comparisons = []
    for row in targets:
        k = key(row)
        expected = F(row["source"])
        require(expected == printed[k], f"Source conversion changed for {k}")
        value = values[k]
        exact = isinstance(value, F)
        delta = value - (expected if exact else float(expected))
        status = "match" if abs(delta) <= F(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, exact=str(value) if exact else "", actual=float(value),
                                residual=float(delta), status=status))
    write_csv("cubic-comparison.csv", comparisons)


check_cubic()

def check_honeycomb():
    """Author archive, Ref. 30. Two spins in the honeycomb cell."""
    import json
    from fractions import Fraction
    from math import factorial


    with open("result.json") as f:
        data = json.load(f)["honeycomb"]
    with open("honeycomb-source.json") as f:
        source = json.load(f)

    require(set(data) == {"C", "chi"}, "Wrong series")
    require(data["chi"][1] == 0.25, "Curie constant")
    values, printed = {}, {}
    for label, obs, start in [("C", "heat_capacity_over_kB", 11), ("chi", "susceptibility", 10)]:
        shift = int(label == "chi")
        series = vector(data[label], 16 - 2*shift, label)
        column = source["raw"][shift]
        for n in range(2, len(series)):
            m = n - shift  # The source uses the power in Tχ.
            y = Fraction(column[m], 2 * (-4)**m * factorial(m))
            y = y/2 if shift else y*n*(n-1)
            k = ("honeycomb", obs, n)
            if n < start:
                require(abs(series[n] - float(y)) <= 2e-12*(1+abs(float(y))), f"Earlier term changed at {k}")
            else:
                values[k], printed[k] = series[n], y

    targets = read_csv("honeycomb-reference.csv")
    assert len(targets)
    comparisons = []
    for row in targets:
        k = key(row)
        require(Fraction(row["source"]) == printed[k], f"Reference changed at {k}")
        delta = values[k] - float(printed[k])
        status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, actual=values[k], residual=delta, status=status))
    write_csv("honeycomb-comparison.csv", comparisons)


check_honeycomb()

def check_kagome():
    """Author archive, Ref. 30, Kagome. Zero and second field powers per three-spin cell."""
    import json
    from fractions import Fraction as F

    from math import factorial

    with open("result.json") as f:
        data = json.load(f)["kagome"]
    with open("kagome-source.json") as f:
        source = json.load(f)

    require(set(data) == {"C", "chi"} and len(data["C"]) == 15 and len(data["chi"]) == 14, "Order")
    values, printed = {}, {}
    for shift, label in enumerate(("C", "chi")):
        obs = ("heat_capacity_over_kB", "susceptibility")[shift]
        for n in range(2, len(data[label])):
            m = n - shift
            y = F(source["raw"][shift][m], 3*(-4)**m*factorial(m))
            y = y/2 if shift else y*n*(n-1)
            value = F(data[label][n])
            k = ("kagome_1", obs, n)
            if n <= 10-shift:
                require(value == y, f"Earlier term changed at {k}")
            else:
                values[k], printed[k] = value, y
    require(F(data["chi"][1]) == F(1, 4), "Curie law")

    targets_csv = read_csv("kagome-reference.csv")
    assert len(targets_csv)
    comparisons = []
    for row in targets_csv:
        k = key(row)
        actual = values[k]
        expected = F(row["source"])
        require(expected == printed[k], f"Source mismatch at {k}")
        exact = isinstance(actual, F)
        delta = actual - expected if exact else actual - float(expected)
        tolerance = F(row["tolerance"]) if exact else float(row["tolerance"])
        status = "match" if abs(delta) <= tolerance else "mismatch"
        comparisons.append(dict(row, exact=str(actual) if exact else "", actual=float(actual),
                                residual=float(delta), status=status))
    write_csv("kagome-comparison.csv", comparisons)


check_kagome()

def check_planes():
    """Ref. 30. The isotropic files and the two pure axes have distinct source entries."""
    import json
    from fractions import Fraction as F
    from math import factorial


    with open("result.json") as f:
        data = json.load(f)["planes"]
    with open("planes-source.json") as f:
        tables = json.load(f)["tables"]

    require(set(data) == {"Square", "Diagonal", "Triangle"}, "Models")
    require(data["Square"] == data["Diagonal"], "Diagonal-only limit changed")
    values, printed = {}, {}
    for name, model, first, order in [("Square", "heisenberg_square", 8, 13),
                                       ("Triangle", "triangle_1", 10, 11)]:
        for shift, col in enumerate(("C", "chi")):
            series = list(map(F, data[name][col]))
            require(len(series) == order+1-shift, (name, col, "order"))
            if shift:
                require(series[:2] == [0, F(1, 4)], "Curie law")
            for n in range(2, len(series)):
                m = n - shift
                term = F(tables[name]["raw"][shift][m], factorial(m)*(-4)**m)
                target = term/2 if shift else n*(n-1)*term
                if n < first-shift:
                    require(series[n] == target, (name, col, n, "prefix"))
                else:
                    k = (model, "susceptibility" if shift else "heat_capacity_over_kB", n)
                    values[k], printed[k] = series[n], target

    # The two-exchange source tabulates the field channel as Tχ.
    for shift, col in enumerate(("C", "chi")):
        raw = tables["SquareJ1J2"]["raw"][shift]
        for n in range(2-shift, 14-2*shift):
            for lattice, j in [("Square", 0), ("Diagonal", n)]:
                term = F(raw[n-j][j], factorial(n)*(-4)**n)
                target = term/2 if shift else n*(n-1)*term
                actual = F(data[lattice][col][n+shift])
                if n < 10-2*shift:
                    require(target == actual, (lattice, col, n, "axis prefix"))
                else:
                    obs = "Tchi" if shift else "C"
                    k = ("grid_square", f"{obs} coupling^{j}", n)
                    values[k], printed[k] = actual, target

    targets = read_csv("planes-reference.csv")
    assert len(targets)
    comparisons = []
    for row in targets:
        k = key(row)
        value, expected = values[k], F(row["source"])
        require(expected == printed[k] and F(row["tolerance"]) == 0, f"Changed target at {k}")
        delta = value - expected
        comparisons.append(dict(row, exact=str(value), actual=float(value), residual=float(delta),
                                status="match" if not delta else "mismatch"))
    write_csv("planes-comparison.csv", comparisons)


check_planes()

def check_pyrochlore():
    """Compare the GLC series with the local source transcription."""
    import json
    from fractions import Fraction as F
    from math import factorial

    with open("result.json") as f:
        data = json.load(f)["pyrochlore"]
    values, printed = {}, {}
    with open("pyrochlore-source.json") as f:
        source = json.load(f)["data"]

    runs = {"Pyrochlore": data}
    orders = {"Pyrochlore": 11}
    models = {"Pyrochlore": "pyrochlore"}
    require(set(runs) == set(orders), "Lattice list changed")
    for lat, order in orders.items():
        series = runs[lat]
        C, log_z, chi = [list(map(F, series[k])) for k in ("C", "log_z", "chi")]
        require(len(C) == len(log_z) == order+1 and len(chi) == order, "Incomplete series")
        require(chi[1] == F(1,4), "Spin-½ Curie constant")
        raw = source[lat]["raw"]
        sites = source[lat]["nsites"]
        for n in range(2, order+1):
            require(C[n] == n*(n-1)*log_z[n], "Heat capacity and log Z disagree")
            m = n-1  # χ carries one more power of β than Tχ.
            heat = F(raw[0][n]*n*(n-1), sites*(-4)**n*factorial(n))
            terms = [("heat_capacity_over_kB", n, C[n], heat)]
            # The author file supplies only the zero-field row here.
            for observable, power, result, target in terms:
                k = models[lat], observable, power
                if n < 9:
                    require(result == target, f"Lower-order control changed for {k}")
                else:
                    values[k], printed[k] = result, target

    targets = read_csv("pyrochlore-reference.csv")
    assert len(targets)
    comparisons = []
    for row in targets:
        k = key(row)
        expected = F(row["source"])
        require(expected == printed[k], f"Source conversion changed for {k}")
        value = values[k]
        exact = isinstance(value, F)
        delta = value - (expected if exact else float(expected))
        status = "match" if abs(delta) <= F(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, exact=str(value) if exact else "", actual=float(value),
                                residual=float(delta), status=status))
    write_csv("pyrochlore-comparison.csv", comparisons)


check_pyrochlore()

def check_square():
    """Ref. 30, SquareJ1J2. Compare the full heat and reduced-susceptibility polynomials."""
    import json
    from fractions import Fraction as F
    from math import factorial


    with open("result.json") as f:
        data = json.load(f)["square"]
    with open("square-source.json") as f:
        source = json.load(f)

    grid = {tuple(map(int, pair.split(","))): result for pair, result in data.items()}
    require(len(grid) == 11 and set(grid) == set(map(tuple, source["directions"])), "Wrong exchange grid")
    for row in grid.values():
        require(set(row) == {"C", "chi"} and len(row["C"]) == 10 and len(row["chi"]) == 9, "Wrong series")
        require(F(row["chi"][1]) == F(1, 4), "Curie constant")


    def polynomial(label, n, degree):
        # Divide out J₁^degree. The pure J₂ sample checks the highest coefficient.
        samples = {(a, b): F(row[label][n]) for (a, b), row in grid.items()}
        points = [(F(b, a), value / a**degree) for (a, b), value in samples.items() if a]
        nodes, values = zip(*points[:degree+1])
        c = monomials(nodes, values)
        for (a, b), value in samples.items():
            predicted = sum(v * a**(degree-m) * b**m for m, v in enumerate(c))
            require(predicted == value, f"Inconsistent {label} grid at {a},{b}, power {n}")
        return c


    values, printed = {}, {}
    for obs, first, last in [("Tchi", 1, 7), ("C", 2, 9)]:
        raw = source["raw"][int(obs == "Tchi")]
        for n in range(first, last+1):
            c = polynomial("chi" if obs == "Tchi" else "C", n + int(obs == "Tchi"), n)
            for m, value in enumerate(c):
                row = raw[n-m]
                if m >= len(row):
                    require(obs == "C" and n-m == 1 and len(row) == 1, "Unexpected absent term")
                    term = 0
                else:
                    term = row[m]
                y = F(term, (-4)**n * factorial(n))
                y = y/2 if obs == "Tchi" else y*n*(n-1)
                k = ("grid_square", f"{obs} coupling^{m}", n)
                if n == last:
                    values[k], printed[k] = value, y
                else:
                    require(y == value, f"Earlier term changed at {k}")

    targets = read_csv("square-reference.csv")
    assert len(targets)
    comparisons = []
    for row in targets:
        k = key(row)
        value, expected = values[k], F(row["source"])
        require(expected == printed[k] and F(row["tolerance"]) == 0, f"Changed target at {k}")
        delta = value - expected
        status = "match" if abs(delta) <= F(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, exact=str(value), actual=float(value), residual=float(delta), status=status))
    write_csv("square-comparison.csv", comparisons)


check_square()

def check_square14():
    """Compare the GLC series with the local source transcription."""
    import json
    from fractions import Fraction as F
    from math import factorial

    with open("result.json") as f:
        data = json.load(f)["square14"]
    values, printed = {}, {}
    with open("square14-source.json") as f:
        source = json.load(f)
    require(len(data["chi"]) == 14 and len(data["C"]) == 15, "Thermal order")
    require(data["chi"][1] == 0.25, "Curie coefficient")
    c, x = data["C"][14], data["chi"][13]  # Tχ at degree 12.
    table = source["data"]
    for lat, model in [("Square", "heisenberg_square"), ("TriangleJ1J1p", "grid_tri")]:
        raw = table[lat]["raw"]
        # The triangular polynomial reduces to the square lattice at zero diagonal exchange.
        for i, obs, n, result in [(0, "C", 14, c), (1, "Tchi", 12, x)]:
            v = raw[i][n]
            if lat == "Square":
                label = ("heat_capacity_over_kB", "susceptibility")[i]
                k = model, label, n+i
            else:
                v = v[0]
                k = model, obs + " coupling^0", n
            factor = F(1,2) if i else n*(n-1)
            values[k], printed[k] = result, factor * F(v, (-4)**n*factorial(n))

    # Each pure square-lattice axis is a collection of identical square nets per spin.
    raw = table["SquareJ1J2"]["raw"][1]
    for j in (0,12):
        k = "grid_square", f"Tchi coupling^{j}", 12
        values[k], printed[k] = x, F(raw[12-j][j], 2*(-4)**12*factorial(12))

    targets = read_csv("square14-reference.csv")
    assert len(targets)
    comparisons = []
    for row in targets:
        k = key(row)
        expected = F(row["source"])
        require(expected == printed[k], f"Source conversion changed for {k}")
        value = values[k]
        exact = isinstance(value, F)
        delta = value - (expected if exact else float(expected))
        status = "match" if abs(delta) <= F(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, exact=str(value) if exact else "", actual=float(value),
                                residual=float(delta), status=status))
    write_csv("square14-comparison.csv", comparisons)


check_square14()

def check_triangle():
    """Compare the tenth-degree Tχ polynomial and the available pure exchange terms."""
    from fractions import Fraction
    import json
    from math import factorial

    with open("result.json") as f:
        data = json.load(f)["triangle"]

    grid = {Fraction(j): vector(a, 10, j) for j, a in data["grid"].items()}
    nodes = [Fraction(x) for x in (1, -1, 0.5, -0.5, 0.875, -0.875, 0.25, -0.25, 2, -2)]
    require(set(grid) == {0, *nodes}, "Missing triangular-lattice samples")
    for j, series in grid.items():
        close(series[0], 0.25, "Curie coefficient")
        close(series[1], -(2+j)/8, "Exchange directions")


    def endpoint(observable, n, diagonal):
        # J = 0 gives a unit chain. J′ = 0 gives a square lattice at exchange −4.
        lattice, exchange = ("chain", 1) if diagonal else ("square", -4)
        key = "susceptibility" if observable == "Tchi" else "heat_capacity_over_kB"
        row = data[lattice][key + "_per_site"]
        power = n + (observable == "Tchi")
        require(row["known_order"] >= power, f"Missing {lattice} power {power}")
        return Fraction(row["coefficients"][power]) / exchange**n


    # Fix the highest power from the independent chain, leaving degree nine.
    lead = endpoint("Tchi", 10, True)
    tail = [Fraction(grid[x][10]) - lead * x**10 for x in nodes]
    terms = monomials(nodes, tail) + [lead]
    close(float(terms[0]), grid[0][10], "Unused J′ = 0 sample")
    close(float(terms[0]), float(endpoint("Tchi", 10, False)), "Exact square limit")
    values = {("grid_tri", f"Tchi coupling^{j}", 10): float(c) for j, c in enumerate(terms)}
    for kind, n, j in [("Tchi", 11, 0), ("Tchi", 11, 11), ("Tchi", 12, 12),
                       ("Tchi", 13, 13), ("Tchi", 14, 14), ("C", 12, 0), ("C", 12, 12),
                       ("C", 13, 0), ("C", 13, 13), ("C", 14, 14)]:
        values["grid_tri", f"{kind} coupling^{j}", n] = float(endpoint(kind, n, j == n))

    # Keep the source normalization separate from the extraction above.
    targets = {}
    for row in read_csv("triangle-printed.csv"):
        kind = row["kind"]
        i, j = int(row["axial"]), int(row["diagonal"])
        n = i + j
        factor = Fraction(1, 2) if kind == "Tchi" else n*(n-1)
        normalized = Fraction(int(row["raw"]), (-4)**n * factorial(n)) * factor
        targets["grid_tri", f"{kind} coupling^{j}", n] = normalized
    require(targets.keys() == values.keys(), "Source powers")
    for x in grid:
        expected = sum(targets["grid_tri", f"Tchi coupling^{j}", 10] * x**j for j in range(11))
        require(abs(Fraction(grid[x][10]) - expected) <= 2e-13 + 2e-12*abs(expected),
                f"Direct check at J′ = {x}")

    references = read_csv("triangle-reference.csv")
    assert len(references)
    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        key = row["model"], row["observable"], int(row["power"])
        require(Fraction(row["source"]) == targets[key], "Reference normalization changed")
        residual = actual - float(targets[key])
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("triangle-comparison.csv", comparisons)


check_triangle()
