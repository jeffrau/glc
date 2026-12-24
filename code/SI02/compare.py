import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d4435bb7d7ee563d76630ee2393d19d42d6266f2f427a41ae00b792c38f6d7dc"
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


def key(row):
    return (row['model'], row['observable'], int(row['power']))

"""Tables 1–4. At fixed x and y evaluate each coefficient as one polynomial sum."""
import csv
import json
import math
import numpy as np
from numpy.polynomial import chebyshev as cheb

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

predictions = {}
for sample in data:
    z, x, y = sample["z"], sample["x"], sample["y"]
    p = 2*math.sinh(y)/(math.exp(-x)+2*math.cosh(y))
    q = 2*math.cosh(y)/(math.exp(-x)+2*math.cosh(y))
    nodes = sample["nodes"]
    values = np.array(sample["samples"])
    zero = p if y else q
    fit = cheb.chebfit(nodes, values[:, -1]-zero, len(nodes)-1)
    a = cheb.cheb2poly(fit)[:5] * (2*z/sample["span"])**np.arange(5)
    if y:
        # M₂ is unchanged. At cubic order the extra field −2zu³ M₂
        # contributes through the unperturbed variance q−p².
        # At quartic order the response to the cubic field shift includes
        # 2z(q−p²)²u. This cancels the cubic feedback in the quartic field.
        a[4] -= 2*z*(q-p*p)*a[3]
        a[3] -= 2*z*(q-p*p)*a[2]
    key = f'{sample["name"]}_{x}_{y}'
    predictions.setdefault(key, []).append(a)

for row in rows:
    n = int(row["power"])
    lo, hi = predictions[row["model"]]
    actual = hi[n]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    # In the z group of Table 4, test the simple-pole coefficient 4
    # required by regularity at x=0 in place of the printed 41.
    difference = ""
    if n == 4 and row["observable"] == "response":
        name, x, _ = row["model"].split("_")
        x = float(x)
        z = {"fcc":12,"bcc":8,"sc":6}[name]
        difference = delta + 37*z*2/(2+math.exp(-x))/x
    row.update(diagnostic_residual=difference, actual=actual, residual=delta, status=status, grid_change=abs(actual-lo[n]))

with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
