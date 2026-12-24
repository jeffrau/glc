import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "eceda0c004f86971814b86f4e7b8ab08125b2a94671525a7ed615b6b81fdc99b"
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
import glc
from math import fsum
from fractions import Fraction

runs = {k:glc.NLCEResult(r) for k,r in data.items()}
index = {k:{t:j for j,t in enumerate(r["input"]["expansion"]["temperatures"])}
         for k,r in data.items()}
values = {}
for row in targets:
    key = row["model"]
    run = runs[key]
    n = int(row["power"])
    assert n in run.orders
    t = float(row["x"])
    j = index[key][t]
    series = row["series"]
    method = row["method"]
    # The raw linked increments are per four-site primitive cell.
    weights = {"Euler3":[1,1,1,.5], "Euler4":[1,1,1,.75,.25]}
    w = weights.get(method,[1]*(n+1))
    quantity = {"M_over_h":"log_partition","C_over_R":"heat_capacity","S_over_R":"entropy"}[series]
    def value(name):
        col = index[name][t]
        total = Fraction(0)
        for level,factor in enumerate(w):
            channels = data[name]["increments"][level]
            u = next(c for c in channels if c["quantity"]==quantity)
            total += Fraction(factor)*Fraction(u["values"][col][0])
        return total/4
    if series=="M_over_h":
        # Centered derivative of T log Z over a field interval of one microtesla.
        field = {"h02":.2,"h1":1,"h3":3,"h5":5}[key.split("_")[1]]
        delta = value(key[:-4]+"hi") - value(key[:-4]+"lo")
        y = float(delta)*1e6*t/(0.6717138156258398*field)
    else:
        y = float(value(key))

    values[key,row["observable"],n,t] = y

results = []
for row in targets:
    key = row["model"], row["observable"], int(row["power"]), float(row["x"])
    actual = values[key]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
