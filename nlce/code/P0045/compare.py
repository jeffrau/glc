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
    "reference.csv": "2b96a3cf168f456a5d75cac338142e8f797ea0af8b128a3532f234041f9d1d99"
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


import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

import numpy as np
with open("temperatures.json") as f:
    T = json.load(f)
chi = np.array(data)
# Average the response first, then invert after converting to molar units.
scale = .37514809612095706 * .08617333262145 * 2.45**2
inverse = 1/(scale*chi.mean(axis=0))
error = inverse * chi.std(axis=0,ddof=1)/np.sqrt(len(chi))/chi.mean(axis=0)
results = []
for row in targets:
    i = T.index(float(row["x"]))
    y = inverse[i]
    results.append(dict(row, actual=y, residual=y-float(row["source"]),
                        simulation_se=error[i], first_half=1/(scale*chi[:8,i].mean()),
                        second_half=1/(scale*chi[8:,i].mean()), status="ungraded"))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
