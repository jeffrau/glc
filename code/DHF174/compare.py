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
    "reference.csv": "e6377f40a698671d0d420ff13556425dcfae52a16aa21a3cb0a37ba93777e857"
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

"""Strong-square octahedral chain in high field.
Fig. 1(b), Eqs. (2.12)–(2.17) and distorted parameters of Fig. 3.
"""

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values = {}
for i, (links, series, controls) in enumerate(data):
    grid = [[j / 8] for j in range(5)]
    for points in [series] + controls:
        require([q["q"] for q in points] == grid, "Momentum grid")
    require(len(controls) == 4, "Symmetric offsets")
    mode = [vector(p["branches"][0]["energy"], 2, "Lowest mode") for p in series]
    mean = (mode[0][2] + mode[-1][2]) / 2
    hopping = (mode[0][2] - mode[-1][2]) / 2
    for j, row in enumerate(mode):
        a, b, c, d = [4 + p[j]["branches"][0]["energy"][1] for p in controls]
        quadratic = (4 * (c + d - 4) / 0.0002 - (a + b - 4) / 0.0008) / 3
        require(abs(row[2] - quadratic) < 1e-9, "Full five-band control")
        close(row[0], mode[0][0], "Uncoupled")
        close(row[1], mode[0][1], "Linear")
        close(row[2], mean + hopping * cos(pi * j / 4), "Cosine form")
    for n, x in enumerate([mode[0][0], mode[0][1], mean]):
        values[str(i), "mean", n] = x
    values[str(i), "cos", 2] = hopping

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
