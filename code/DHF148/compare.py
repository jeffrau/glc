import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "4ebd76d314e62130fb1fc846543a3cbeb4ed6b8ca90582d611bdbe9aaf7fdc75"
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

"""A polarized triplet on a rung ladder.
Ladder example and Eq. (1.20), pp. 14–15.
"""
import json
from fractions import Fraction



def series(c):
    for re, im in c:
        close(im, 0, "Real entries")
    return vector([u for u, v in c], 2, "Matrix element")


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values, checks = {}, []
for (h, e, hops, pairs, bands), B in zip(data, [.65, .8], strict=True):
    close(h, B, "Field")
    t = {i: series(c) for i, c in hops}
    v = {}
    for (a, b, d), (i, j, f), shift, c in pairs:
        require(a == b == i == j == 0 and d == f, "One flavor")
        v[d[0], shift[0]] = series(c)
    close(vector(e, 2, "Vacuum")[2], -3/8, "Two-rung trace")
    close(t[0][0], 1-h, "Polarization")
    close(t[2][2]+v[1, 1][2], 0, "Blocked hop")
    vals = {("t1", 1): t[1][1], ("t2", 2): -t[2][2], ("correlated", 2): -v[1, 1][2],
            ("v1", 1): v[1, 0][1], ("v1", 2): v[1, 0][2], ("v2", 2): v.get((2, 0), [0]*3)[2],
            ("mu", 2): -t[0][2]}
    for (name, n), z in vals.items():
        close(values.setdefault(("Eq1.20", name, n), z), z, "Field independence")
    if h == .65:
        values["Eq1.20", "mu", 0] = -t[0][0]
    for row, q, c1, c2 in zip(bands, [0, .25, .5], [1, 0, -1], [1, -1, 1], strict=True):
        require(row["q"] == [q], "Momentum")
        line = vector(row["branches"][0]["energy"], 2, "Triplet")
        close(line[1], 2*t[1][1]*c1, "Leg hopping")
        v2 = t[0][2]+2*t[2][2]*c2
        close(line[2], v2, "Two-step contribution")
        checks.append(dict(B=h, q=q, band=line[2], reconstructed=v2, printed=-.75-.5*c2))
write_csv("dispersion.csv", checks)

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
