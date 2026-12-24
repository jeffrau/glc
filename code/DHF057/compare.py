import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "1583c5b52507b99a8bbaa9dc8fd66d6aa3e5aa431769f528ab67b6a047e181ff",
    "rungs-reference.csv": "fb4d073a634fdeac5866f668a660506c93ed4d8ef20982e6a33913c6ecff4e6b"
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

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def hopping_sum(r, n, harmonic=None, staggered=False, flavor=0):
    terms = []
    for h in r['hopping']:
        if h['a'] == h['b'] == flavor:
            d = h['delta'][0]
            if harmonic is None or abs(d) == harmonic:
                x, y = h['coefficients'][n]
                close(y, 0, 'imaginary hopping')
                terms.append(-x if staggered and d % 2 else x)
    return math.fsum(terms)

def interpolate(nodes, values):
    require(len(nodes) == len(values) > 0, 'Incomplete polynomial data')
    return monomials(nodes, values)

def key(row):
    return (row['model'], row['observable'], int(row['power']))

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

def check_base():
    """Eq. (4.1).
    Expand the physical M=+1 gap as a polynomial in the leg anisotropy.
    """
    import json
    from fractions import Fraction as F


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
    nodes = [-1.5, -1, -.5, 0, .5, 1, 1.5, .7]
    gaps = []
    for d in nodes:
        r = data[f"xxz_{d}"]
        frame, = r["local_frames"]
        i, = [j for j, col in enumerate(frame["retained"])
              if abs(complex(*frame["rotation"][0][col])) > .999]
        gaps.append([hopping_sum(r, n, staggered=True, flavor=i) for n in range(7)])
    for n in range(7):
        poly = interpolate(nodes[:-1], [v[n] for v in gaps[:-1]])
        close(sum(c*F(nodes[-1])**i for i, c in enumerate(poly)), gaps[-1][n], "XXZ holdout")
        for i, c in enumerate(poly):
            key = ("rung_xxz", f"gap Delta^{i}", n)
            if key in keys:
                values[key] = c
            else:
                close(c, 0, "unprinted power")

    assert len(values) == len(references)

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

def check_rungs():
    """Recover all powers of XXZ anisotropy in Eqs. (4.3)–(4.10)."""
    import json
    import math
    from fractions import Fraction


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["rungs"]
    references = read_csv("rungs-reference.csv")

    fields = [("open3", "hc1", 0.25), ("open3", "hc2", 1.25),
              ("tube4", "gap", 0.4), ("tube4", "hc1", 1.2), ("tube4", "hc2", 1.8),
              ("open4", "gap", 0.4), ("open4", "hc1", 0.9), ("open4", "hc2", 1.5)]
    nodes = [-1, 0, 1, -2, 2]
    require(len(data) == 48, "eight observables at six anisotropies")
    refs = set()
    for row in references:
        numerator = math.fsum(int(row[k])*math.sqrt(t)
                              for k, t in zip(("rational", "sqrt2", "sqrt3", "sqrt6"), (1, 2, 3, 6)))
        close(numerator/int(row["denominator"]), float(Fraction(row["source"])), row["equation"])
        refs.add((row["model"], row["observable"], int(row["power"])))

    values, samples, harmonics = {}, [], []
    for shape, obs, h in fields:
        order = 2 if shape == "open4" else 4
        sign = -1 if obs == "hc1" else 1
        series = {}
        for delta in nodes + [0.5]:
            r = data[f"{shape}_{h}_{delta}"]
            require(r["computed_order"] == order and len(r["excitation_flavors"]) == 1, (shape, obs))
            close(r["input"]["model"]["field"][2], h, "Zeeman field")
            require(hopping_sum(r, 1, staggered=True) < hopping_sum(r, 1), "k = pi minimum")
            # A hole costs h - hc1. A particle costs hc2 - h (or gap - h).
            series[delta] = []
            for n in range(order+1):
                raw = hopping_sum(r, n, staggered=True)
                x = sign*raw + (h if n == 0 else 0)
                series[delta].append(x)
                samples.append(dict(shape=shape, observable=obs, h=h, delta=delta,
                                    power=n, excitation_pi=raw, field_or_gap=x))
                if delta == 1 and obs == "gap" and shape == "open4":
                    for k in range(n+1):
                        v = hopping_sum(r, n, harmonic=k) + (h if n == 0 else 0)
                        harmonics.append(dict(power=n, harmonic=k, coefficient=v))
        for n in range(order+1):
            poly = interpolate(nodes, [series[d][n] for d in nodes])
            close(sum(x*0.5**j for j, x in enumerate(poly)), series[0.5][n], (shape, obs, n))
            for j, x in enumerate(poly):
                key = shape, f"{obs} Delta^{j}", n
                if key in refs:
                    values[key] = float(x)
                else:
                    close(float(x), 0, key)
    write_csv("fields.csv", samples)
    write_csv("harmonics.csv", harmonics)

    assert len(values) == len(references)

    comparisons = []
    for row in references:
        actual = values[row["model"], row["observable"], int(row["power"])]
        source = float(Fraction(row["source"]))
        residual = actual - source
        tolerance = float(row["tolerance"])
        status = "match" if abs(residual) <= tolerance else "mismatch"
        comparisons.append(dict(row, actual=actual, residual=residual, status=status))

    write_csv("rungs-comparison.csv", comparisons)


check_rungs()
