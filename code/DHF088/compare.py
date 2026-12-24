import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['reference'])
inventory = {
    "figure.csv": "ace92a56d07f40196b329f9828f97a560e490d89416c51f1454be07c45dc8aae"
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

"""Fig. 2. Seventh-order one-triplon energy in units of the rung exchange."""
import json
import math

import glc


def momentum(x):
    # Each leg takes one plot unit. GLC measures q in reciprocal lattice units.
    if x <= 1:
        return [x/2, 0]
    if x <= 2:
        return [0.5, (x-1)/2]
    return [(3-x)/2, (3-x)/2]


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

spectra = {kappa: glc.Result(result) for kappa, result in data.items()}
rows = []
for point in read_csv("figure.csv"):
    kappa = point["curve"]
    q = momentum(float(point["x"]))
    band, = spectra[kappa].spectrum([q], at=0.1)
    a, b, c = band["energies"]
    require(max(a, b, c) - min(a, b, c) < 1e-10, "Triplet splitting")

    # Use the pointwise uncertainty in the published ordinate.
    tolerance = float(point["tolerance"])
    require(math.isfinite(a) and tolerance > 0, point)
    residual = a - float(point["reference"])
    units = abs(residual) / tolerance
    rows.append(dict(**point, actual=a, residual=residual, units=units,
                     status="match" if units <= 1 else "disputed", qx=q[0], qy=q[1]))

require(len(rows) == 271, "Figure coverage changed")
write_csv("curve.csv", rows)
