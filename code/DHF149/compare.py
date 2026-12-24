import math
from fractions import Fraction
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "917ea5ae39af21b9fd2db8b7204ae296ba8855b3c95ed3606df829b38406cb55",
    "weights-reference.csv": "cc96c2abab76fabeb37087dda1b88ec5cda41b1406b78eb80e53b2f6fa298375"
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

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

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
    with open("result.json", encoding="utf-8") as stream:
        data = json.load(stream)["base"]

    values = {}
    for (w, y, bands), axis in zip(data, [(1, 0), (0, 1), (1, .5), (1, .25)], strict=True):
        require((w, y) == axis, "Couplings")
        key = f"w{Fraction(w)}y{Fraction(y)}"
        require([r["q"] for r in bands] == [[0], [.25], [.5]], "One-body grid")
        x, u, v = [vector(r["branches"][0]["energy"], 2, "Band") for r in bands]
        close(x[1]+v[1], 0, "Opposite slopes")
        close(u[1], 0, "First-order range")
        values[key, "one cos1", 1] = x[1]
        values[key, "one cos0", 2] = (x[2]+2*u[2]+v[2])/4
        values[key, "one cos1", 2] = (x[2]-v[2])/2
        values[key, "one cos2", 2] = (x[2]-2*u[2]+v[2])/4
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

def check_weights():
    """Eqs. (40)–(41), λ = 0. Expand both intensities through order ν²."""
    import json

    with open("result.json") as f:
        data = json.load(f)["weights"]
    values = {}
    for j, (q, one, pair) in enumerate(data):
        assert q == j/8 and abs(one[1]) < 1e-12
        assert abs(one[2]+pair) < 1e-12
        if j:
            key = str(j)+"/8"
            values[key, "S1", 0] = one[0]
            values[key, "S1", 2] = one[2]
            values[key, "S2", 2] = pair

    comparisons = []
    for row in read_csv("weights-reference.csv"):
        x = values.pop((row["model"], row["observable"], int(row["power"])))
        residual = x - float(row["source"])
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
        comparisons.append(dict(row, actual=x, residual=residual, status=status))
    assert not values
    write_csv("weights-comparison.csv", comparisons)


check_weights()
