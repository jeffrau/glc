from fractions import Fraction
from hashlib import sha256
from math import cos
from math import pi
import csv
import json
import math

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "02c71f734bc0091fb0d8831f8dd48b60220cdd527deb50ee293e5b7583ec1c8c"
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

"""First-order splitting of overlapping valley states.
Journal Fig. 2 and Sec. III C. Only the global minimum tests the printed energy.
"""

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

require([x for x, _ in data] == [0, 0.002, -0.002, 0.001, -0.001], "Modulations")
values = {}
for i, label in enumerate(("0", "1/4", "1/2")):
    pairs = []
    for x, points in data:
        require(points[i]["q"] == [i / 4], "Doubled cell")
        levels = []
        for band in points[i]["branches"]:
            h, j, j2 = vector(band["energy"], 2, "One flip")
            close(h, 6, "Zeeman offset")
            close(j2, 0, "Closed sector")
            levels.extend([j] * band["multiplicity"])
        require(len(levels) == 4, "Band count")
        pairs.append(levels[:2] if x >= 0 else levels[1::-1])
    close(*pairs[0], "Unsplit degeneracy")
    values[label, "exchange", 0] = pairs[0][0]
    for channel, (_, a, b, c, d) in zip(("moving", "fixed"), zip(*pairs)):
        coarse, fine = (a - b) / 0.004, (c - d) / 0.002
        require(abs(coarse - fine) < 1e-7, "Step convergence")
        values[label, channel, 1] = (4 * fine - coarse) / 3
    control = -(2 / 3) / (1 - cos(pi * i / 4) ** 2 / 9)
    require(abs(values[label, "moving", 1] - control) < 1e-9, "Valley overlap")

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
