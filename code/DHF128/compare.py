import math
import numpy as np
from fractions import Fraction
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "correlations-reference.csv": "e076a081d6021608579c3bee7a11959e3b357dcf16ab859f55da937f198aba07",
    "reference.csv": "3bd4665358f7f3808b809aa78a894c5c89440f30f8283e6de472fff477baee00"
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

"""Plateau-edge triplets in two- and three-leg ladders.
Three-leg Eqs. (23)–(26), (29)–(30), (33), two-leg Eqs. (36), (39), (41).
"""
import json
from fractions import Fraction



def harmonics(bands, mult=1):
    require([p["q"] for p in bands] == [[0], [.25], [.5]], "Three Fourier samples")
    lines = []
    for point in bands:
        branch, = point["branches"]
        require(branch["multiplicity"] == mult, "Rung degeneracy")
        lines.append(vector(branch["energy"], 2, "Dispersion"))
    return [[(a+2*b+c)/4, (a-c)/2, (a-2*b+c)/4] for a, b, c in zip(*lines)]


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)["base"]
references = read_csv("reference.csv")

values = {}

def emit(tag, label, n, line):
    for k, v in enumerate(line):
        key = tag, "cos"+str(k)+" "+label, n
        if key in keys:
            values[key] = v
        else:
            close(v, 0, "Absent harmonic")


keys = {(r["model"], r["observable"], int(r["power"])) for r in references}
for name, tag in [("open_high", "23"), ("open_up", "25"), ("open_down", "29"), ("triangle", "33")]:
    h = harmonics(data[name], 2 if name == "triangle" else 1)
    for n, line in enumerate(h):
        emit(tag, "J", n, line)
    # Independent plateau edges obtained by closing the gap at π.
    sign = -1 if tag == "25" else 1
    field = {"23": 1.75, "25": 1.25, "29": .25, "33": 1.75}[tag]
    edge = [field*int(n == 0)-sign*(u-v+w) for n, (u, v, w) in enumerate(h)]
    for x, y in zip(edge, {"23": [1.5, 2, 0], "25": [1.5, -1, .75], "29": [0, 2, -2/9], "33": [1.5, 2, 0]}[tag]):
        close(x, y, "Critical field")
for name, tag in [("doublet_high", "39"), ("doublet_low", "41")]:
    a, b, c, check = map(harmonics, data[name])
    emit(tag, "base", 0, a[0])
    for n in (1, 2):
        emit(tag, "J1", n, a[n])
        emit(tag, "J2", n, b[n])
        cross = [z-x-y for x, y, z in zip(a[n], b[n], c[n])]
        emit(tag, "J1J2", n, cross)
        for x, y, z, v in zip(a[n], b[n], cross, check[n]):
            close(x*.5**n+y*.25**n+z*.125, v, "Independent diagonal and leg setting")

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

with open("result.json") as f:
    data = json.load(f)["correlations"]
rows = read_csv("correlations-reference.csv")

for k in ("z","zz","pm"):
    np.testing.assert_allclose(data[k+"1"], data[k+"3"], rtol=0, atol=2e-13)
np.testing.assert_allclose(np.sum([data["z"+j] for j in "123"],axis=0), [.5,0], rtol=0, atol=2e-13)
values = {(k,n):v for k,terms in data.items() if k[-1]!="3" for n,v in enumerate(terms)}

for r in rows:
    v = float(values.pop((r["observable"],int(r["power"]))))
    if not math.isfinite(v):
        raise ValueError("Nonfinite coefficient")
    delta = v-float(Fraction(r["source"]))
    ok = abs(delta)<=float(r["tolerance"])
    r.update(actual=v, residual=delta, decision="inside" if ok else "outside")
assert not values
with open("correlations-comparison.csv","w",newline="",encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
