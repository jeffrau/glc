import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "9bd009d77c19b337c3179ffdda8b5f398eceb2c76abac31806cddee5e9c8d2ed",
    "thermal-reference.csv": "2eee2bfda39206eb79e6a049242f859ad8c0281b9a6d000f3170f513c587156d"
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
    """Three critical fields of a trimerized chain.
    Eq. (1) p. 2, Eqs. (5)–(6) p. 3, Eqs. (7)–(9) and Sec. II C p. 4.
    """
    import json
    from fractions import Fraction
    from math import fsum


    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    fields = {}
    edges = [("lower", .25, -1), ("upper", .75, 1), ("saturation", 2.25, -1)]
    for (name, h, sign), points in zip(edges, data, strict=True):
        require([p["q"] for p in points] == [[0], [.25], [.5]], "Momenta")
        lines = []
        for point in points:
            branch, = point["branches"]
            require(branch["multiplicity"] == 1, "Unique lowest mode")
            lines.append(vector(branch["energy"], 2, "Gap"))
        require(lines[2][2] < lines[1][2] < lines[0][2], "Minimum at pi")
        fields[name] = [h*(n == 0)+sign*x for n, x in enumerate(lines[-1])]
    values = {("trimer", name, n): v for name, line in fields.items() for n, v in enumerate(line)}

    references = read_csv("base-reference.csv")
    assert len(references)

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

def check_thermal():
    """First two powers of J2/J1 at fixed temperature, Eqs. (13) and (14)."""
    import json

    with open("result.json") as f:
        data = json.load(f)["thermal"]
        betas, grid = data
    by_j = {j: quantities for j, *quantities in grid}
    values = {}
    for i, beta in enumerate(betas):
        for a, name in enumerate(["chi", "C"]):
            def derivative(h):
                def odd(t):
                    return by_j[t][a][i] - by_j[-t][a][i]
                return (8*odd(h) - odd(2*h))/(12*h)
            coarse, medium, fine = map(derivative, [.001, .0005, .00025])
            assert abs(coarse-medium) < 5e-11 and abs(medium-fine) < 5e-12
            values[str(beta), name, 0] = by_j[0][a][i]
            values[str(beta), name, 1] = fine

    comparisons = []
    for row in read_csv("thermal-reference.csv"):
        key = row["model"], row["observable"], int(row["power"])
        x = values.pop(key)
        residual = x - float(row["source"])
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, actual=x, residual=residual, status=status))
    assert not values
    write_csv("thermal-comparison.csv", comparisons)


check_thermal()
