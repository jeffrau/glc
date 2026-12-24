import math, csv, json
from fractions import Fraction
from hashlib import sha256

# Require the original physical keys and tolerances, in any order. Source values remain testable.
inventory = {
    "figure.csv": "6979dd693aec9ba4a1bc7ee6fcbf4ae998d634ae332611f2b4e2d3a384a8707f"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or not all(v and v.strip() for v in row.values()) for row in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items()
                         if k not in {"source", "reference", "value", "printed", "integer", "factor"})
                  for row in rows)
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

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Compare the total transverse intensity and the fraction outside one triplet."""
import json
import math
from fractions import Fraction

import glc

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)


samples = []
for j in range(201):
    # The paper uses the transverse sum per dimer. GLC gives zz per site.
    def weight(name):
        a = data["series"][f"{name}_q{j}_probe0"]["coefficients"]
        require(len(a) == 12, name)
        return 4*glc.Series(a).evaluate(.27)

    total, one = weight("static_structure"), weight("one_particle_weight")
    samples.append((total, 40*(1-one/total) if j else None))


def evaluate(label, x):
    column = int(label != "S")
    j = min(199, int(100*x))
    # Near zero use the even small-q limit for the ratio of two vanishing sums.
    if j == 0 and column:
        v1, v2 = samples[1][1], samples[2][1]
        v = v1+(v2-v1)*((100*x)**2-1)/3
    else:
        left, right = samples[j][column], samples[j+1][column]
        v = left+(right-left)*(100*x-j)
    return v, 11, dict(left_index=j)


# Keep each published coordinate and its own drawing allowance.
rows = []
for point in read_csv("figure.csv"):
    label = point["curve"]
    x, y, tol = (float(point[k]) for k in ("x", "reference", "tolerance"))
    value, order, details = evaluate(label, x)
    error = value - y
    require(math.isfinite(value) and tol > 0, point)
    units = abs(error)/tol
    rows.append(dict(**point, actual=value, residual=error, units=units,
                     status="match" if units <= 1 else "disputed", **details))
require(len(rows) == 598, "Figure coverage changed")
write_csv("curve.csv", rows)

