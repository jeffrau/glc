from fractions import Fraction
from hashlib import sha256
from math import hypot
import csv
import json
import math

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "f0cc30d87b5aa05dfd3a2353f354ee00d7c14a7e14d83fe42b1c9673b4a0a011"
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

"""Transverse exchange and fractional plateaux in an orthogonal-dimer chain.
Eqs. (3)–(4), (19)–(20), (24)–(26), (28)–(29) and (35)–(36), pp. 2, 5 and 7–9.
"""

with open("result.json", encoding="utf-8") as stream:
    result = json.load(stream)
data = result["base"]

require(len(data) == 15, "Block count")
values = {}
for index, j in enumerate((0.25, 0.5, 0.7)):
    shifts = []
    for (g, u, v, h, energy, rows), env in zip(
        data[index * 5 : index * 5 + 5], [(0, 0), (0, 1), (1, 0), (1, 1), (1, 1)], strict=True
    ):
        require(j == g and (u, v) == env, "Neighbour environment")
        cost, w, z = vector(energy, 2, "Block")
        close(w, 0, "No first order")
        if not rows:
            close(
                cost,
                0.125 - h - 0.5 - ((u + v) + (2 - u - v) * hypot(1, j)) / 2,
                "Selected triplet block",
            )
            shifts.append(z)
        else:
            close(z, 0, "Saturation")
            (row,) = rows
            shifts_at_saturation = []
            for pole in row["branches"]:
                gap, linear, q = vector(pole["energy"], 2, "Mobile singlet")
                close(gap, h - 1 - j, "Horizontal singlet")
                close(linear, 0, "No first-order motion")
                shifts_at_saturation.append(q)
            moving, flat = sorted(shifts_at_saturation)
            close(flat, 0, "Unshifted combination")
    a, b, reverse, c = shifts
    close(b, reverse, "01 and 10")
    for label, val in [
        ("low", a),
        ("lower third", 4*b-3*a),
        ("upper third", 3*c-2*b),
        ("upper half", 2*(moving-c)),
        ("sat", -2*moving),
    ]:
        values[str(j), label, 2] = val

references = read_csv("reference.csv")

# Restore the vertical bond (+1/4) and compare with two singlets (−3/2).
# In each magnetic sector the field term is linear and commutes with exchange.
require(sorted(row[0] for row in result["dimer"]) == [.72, .82, 1.23, 1.36], "Fields")
for h, energy, points in result["dimer"]:
    require([pt["q"] for pt in points] == [[0], [.25], [.5]], "Dimer momenta")
    vector(energy, 2, "Per-cell energy")
    sign = 1 if h < 1 else -1
    boundaries = {}
    if h < 1:
        boundaries["start"] = [energy[0] + 1.75 + h, *energy[1:]]
    for point in points:
        branch, = point["branches"]
        gap = vector(branch["energy"], 2, "Dimer gap")
        close(gap[0], sign * (1 - h), "Magnetic sector")
        close(gap[2], (sign + math.cos(2 * math.pi * point["q"][0])) / 2, "Dispersion")
    # The particle and hole both have their minimum at pi.
    require(points[-1]["q"] == [.5], "Minimum")
    boundaries["end" if h < 1 else "full"] = [h + sign * gap[0], sign * gap[1], sign * gap[2]]
    for edge, coeff in boundaries.items():
        for n, value in enumerate(coeff):
            close(values.setdefault(("dimer", edge, n), value), value, "Field independence")

require(len(values) == len(references), "Field coverage")

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
