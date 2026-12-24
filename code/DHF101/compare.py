import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['reference'])
inventory = {
    "figure.csv": "d45bd6f9ed985d52b69a26af8c669a5e95caeb1bc1ed3baf735e367e8c522da3"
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

"""Reproduce Fig. 3 with the exponent-biased Padés of Eq. (3.6)."""
import json
import math

import glc

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

nu = .71
fits = {}
for alpha, row in data.items():
    points = glc.Result(row).band_branches([[.5, .5], [.5, 0]])
    for label, point in zip("NC", points):
        a = glc.Series(point["branches"][0]["energy"])
        require(a.order == 6, alpha)
        fits[label+alpha] = a.power(-1/nu).pade(3, 3), a.pade(3, 3)


def evaluate(label, beta):
    fit, control = fits[label]
    x = 1/beta
    return fit.evaluate(x)**(-nu), 6, dict(unbiased=control.evaluate(x))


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
require(len(rows) == 478, "Figure coverage changed")
write_csv("curve.csv", rows)
