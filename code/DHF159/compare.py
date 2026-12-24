from fractions import Fraction
from hashlib import sha256
import csv
import json
import math

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "633a517702952d3f66b56e90d2b583d5da2bbb712697525a3e66639101f688da"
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

"""All three pair branches near full frustration.
Supplement pp. 3–6, critical field, single triplet and bound-state dispersions ωBS0, ωBS1, ωBS2.
"""

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values, slopes = {}, {}
grid = [[0], [0.25], [0.5]]
for (d, band, boxes), delta in zip(data, [0, 1 / 16, 1 / 8, 1 / 4], strict=True):
    require(d == delta and [r["q"] for r in band] == grid, "Parameters")
    one = [vector(p["branches"][0]["energy"], 1, "Triplet") for p in band]
    for i, (unit, slope) in enumerate(one):
        close(unit, 1, "Rung triplet")
        slopes.setdefault((i, "one"), []).append(slope)
    for box, spins in zip(boxes, [(1, 5), (3,)], strict=True):
        for i, (p, q) in enumerate(zip(box, grid, strict=True)):
            require(p["q"] == q and not p["cutoff_limited"], "Pair momentum and convergence")
            poles = p["shells"][0]["poles"]
            require(sorted(r["multiplicity"] for r in poles) == list(spins), "Pole count")
            for r in poles:
                multiplicity = r["multiplicity"]
                require(
                    r["status"] == ("antibound" if multiplicity == 5 else "bound"), "Continuum side"
                )
                require(r["cutoff_error"] < 1e-11, "Tail error")
                unit, slope = vector(r["energy"], 1, "Pair")
                close(unit, 2, "Two triplets")
                f = (slope - one[2][1]) * (1 - d / 2)
                slopes.setdefault((i, {1: "S", 3: "T", 5: "Q"}[multiplicity]), []).append(f)

# Fit the first three detunings and check the fourth independently.
for (i, s), (z, a, b, check) in slopes.items():
    key = ["0", "pi/2", "pi"][i]
    if s == "one":
        close(z, 0, "Frustrated triplet")
        close(b, 2 * a, "Linear dispersion")
        close(check, 4 * a, "Linear holdout")
        values[key, s, 1] = 16 * a
    else:
        c2 = 128 * (b - 2 * a + z)
        c1 = 16 * (a - z) - c2 / 16
        close(check, z + c1 / 4 + c2 / 16, "Fourth detuning", tol=3e-12)
        values[key, s, 0] = z
        values[key, s, 1] = c1 + z / 2
        values[key, s, 2] = c2 + values[key, s, 1] / 2

references = read_csv("reference.csv")
assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
