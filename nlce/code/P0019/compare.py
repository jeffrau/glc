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
    "reference.csv": "96f234babfffc5c5afabccd848a1a0d2929a5ded4898c455180069be1d74a2e1"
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

import numpy as np
with open("cells.json") as f:
    temperatures = json.load(f)["temperatures"]
with open("multiplicities.json") as f:
    graphs = json.load(f)

# At zero field an articulation point makes the partition function
# factor after conditioning on its spin. Such supports have zero weight.
cells = {k:np.asarray(v,dtype=np.longdouble) for k,v in data.items()}
sums = {}
for family,limit in [("sq_ising_c",15),("sq_ising_d",14),("hc_ising_c",17),("hc_ising_d",15)]:
    lattice = family[:2]
    per_cell = 2 if lattice=="hc" else 1
    weights = {}
    increment = np.zeros((limit+1,3,len(temperatures[lattice])),dtype=np.longdouble)
    for shape,size,count,clean,classes,children in graphs:
        if shape[:2]!=lattice or size>limit:
            continue
        if family.endswith("_d"):
            # Quenched average of observables. Multiplicities include
            # gauge-related signs and identical signed loop polynomials.
            assert sum(number/total for k,number,total in classes)==1
            finite = sum(cells[k]*number/total for k,number,total in classes)
        else:
            finite = cells[clean]
        weights[shape] = finite-sum(mult*weights[child] for child,mult in children)
        increment[size] += count*weights[shape]/per_cell
    sums[family] = np.cumsum(increment,axis=0)

values = {}
for row in targets:
    key = row["model"]
    n = int(row["power"])
    q = ["energy","entropy","heat_capacity"].index(row["series"])
    j = temperatures[key[:2]].index(float(row["x"]))
    values[key,row["observable"],n,j] = float(sums[key][n,q,j])

results = []
for row in targets:
    key = row["model"], row["observable"], int(row["power"]), temperatures[row["model"][:2]].index(float(row["x"]))
    actual = values[key]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
