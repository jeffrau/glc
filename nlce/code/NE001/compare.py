import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "c7b0341ed5f4ace807809cd41cbf39d399b3c583012a60e14c26b39281d09165"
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

import csv
import glc
from math import log10

r = glc.NLCEResult.load("result.json")
grid = {t:k for k,t in enumerate(r.temperatures)}
heat, energy, response = r.heat_capacity(), r.energy, r.susceptibility("z")
assert max(r.orders) == 18
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))
results = []
for row in targets:
    t = float(row["temperature"])
    i, n = grid[t], int(row["sites"])
    obs = row["observable"]
    if obs == "f2_GE_0":
        value = t*t*heat.at_order(n)[i]
    elif obs == "f6_GE_0":
        value = t*response.at_order(n)[i]
    else:
        # T² cancels in the relative error of the energy variance.
        q = energy if obs.startswith("f8a") else heat
        endpoint = q.at_order(18)[i]
        value = log10(abs((q.at_order(n)[i] - endpoint) / endpoint))
    delta = value - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row,actual=value,residual=delta,status=status))
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f,fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
