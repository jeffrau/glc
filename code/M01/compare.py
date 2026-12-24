import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "89347e9c6249de8acda18e62049fd2078858f40c694808dd4840d7e1ee9fb1e1"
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

from math import fsum
values = {}
energy, polarization = data["ising"]
for n in range(0, len(energy), 2):
    values["ising", "4E", n] = 4 * energy[n]
    values["ising", "2M", n] = polarization[n]

# Tables IV–V. The chain energy extends to a higher order than its responses.
for model in ("chain", "columnar", "staggered", "honeycomb"):
    energy, variance, xi_squared, chi = data[model]
    d = 1 if model == "chain" else 2
    scale = 800 if d == 1 else 8
    for n, x in enumerate(energy):
        values[model, f"{scale}E", n] = scale * x

    # μ₀ is three times the staggered z variance. Multiply the series for μ₂ = 2d μ₀ ξ².
    for n, x in enumerate(variance):
        values[model, "4mu0", n] = 12 * x
        values[model, "4mu2", n] = 24 * d * fsum(variance[i]*xi_squared[n-i] for i in range(n+1))
        values[model, "chi", n] = chi[n]


def second(v, length):
    return [2*fsum(v[j]*length[n-j] for j in range(n+1) if n-j<len(length)) for n in range(len(v))]

for key, block in data.items():
    if key in ("i1","i0.8","i0.4"):
        curves = dict(zip(["E","M","L0"],block))
        if key=="i1":
            curves["L2"] = second(block[2],block[3])
    elif key in ("a0.6","a1","a1.6"):
        e, chi, x, lx, z, lz, onsite = block
        delta = float(key[1:])
        v = [b+2*delta*a for a,b in zip(x,z)]
        moment = [b+2*delta*a for a,b in zip(second(x,lx),second(z,lz))]
        curves = {"2E":[2*y for y in e],"A0":v,"A2":moment,"chiZ":chi}
    elif key in ("b1","b50"):
        e, d, z, length, chi = block
        curves = {"2E":e,"D":d,"B0":[3*y for y in z],"B2":[3*y for y in second(z,length)]}
        curves["chiB" if key=="b1" else "chi1000"] = [y*(1 if key=="b1" else 1000) for y in chi]
    else:
        continue
    for observable, series in curves.items():
        for n, value in enumerate(series):
            values[key,observable,n] = value

results = []
for row in targets:
    key = row["model"], row["observable"], int(row["power"])
    actual = values[key]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
