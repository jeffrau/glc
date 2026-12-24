import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['reference'])
inventory = {
    "figure.csv": "d086e3355cc7aab4ecac2f5853541a21a647661aed6ebc7d7f18be4435002bba"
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

"""TlCuCl₃ triplet dispersion. All four cuts in Fig. 5 and the order test in Fig. 6."""
import json
import math

import glc

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

r = glc.Result(data)


def momentum(label, x):
    h, l = {"5b": (0, x), "5c": (x, 2*x+1), "5d": (x, 1.4-2*x)}.get(label, (x, 1))
    return [h, 0, l]


figure = read_csv("figure.csv")
keys = [(p["curve"], float(p["x"])) for p in figure]
points = dict(zip(keys, r.band_branches([momentum(*k) for k in keys]), strict=True))


def evaluate(label, x):
    order = int(label) if len(label) == 1 else 6
    h, _, l = momentum(label, x)
    point = points[label, x]
    require(point["known_order"] == 6, label)
    # Eq. (3) plus channel. The two branches exchange order at the crossings.
    angle = math.pi*(2*h+l)
    expected = -.51*math.cos(math.tau*h)-1.28*math.cos(2*angle)+1.48*math.cos(angle)
    band = min(point["branches"], key=lambda b: abs(b["energy"][1]-expected))
    s = glc.Series(band["energy"])
    require(abs(s.coefficients[1]-expected) < 1e-9, (x, expected))
    return s.truncate(order).evaluate(1), order, dict(h=h, l=l, linear=expected)


rows = []
for point in figure:
    label = point["curve"]
    x, y, tol = (float(point[k]) for k in ("x", "reference", "tolerance"))
    value, order, details = evaluate(label, x)
    error = value - y
    require(math.isfinite(value) and tol > 0, point)
    units = abs(error)/tol
    rows.append(dict(**point, actual=value, residual=error, units=units,
                     status="match" if units <= 1 else "disputed", **details))
require(len(rows) == 1823, "Figure coverage changed")
write_csv("curve.csv", rows)
