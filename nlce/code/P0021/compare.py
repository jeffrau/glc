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
    "reference.csv": "6a25d57985c0c64aaf98477e00b77ce0ef1f619618328e1036dce864e1257d92"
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

import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

from math import cos,pi,exp,fsum,log10
import glc

# Thermodynamic reference from Eq. (42) at zero chemical potential.
def thermodynamic_energy(t,count):
    eps = [-2*cos(2*pi*j/count) for j in range(count)]
    return fsum(e/(1+exp(e/t)) for e in eps)/count

run = glc.NLCEResult(data)
values = {}
for row in targets:
    t = float(row["T"])
    ell = int(row["x"])
    assert ell <= int(row["power"]) <= run.order
    limit = thermodynamic_energy(t,8192)
    assert abs(limit-thermodynamic_energy(t,4096)) < 1e-14
    energy = run.energy.at_order(ell)[list(run.temperatures).index(t)]
    # Both axes are logarithmic. Ordinate is the magnitude of the relative error.
    values[row["model"],row["observable"],ell] = log10(abs((energy-limit)/limit))

results = []
for row in targets:
    key = row["model"], row["observable"], int(row["x"])
    actual = values[key]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
