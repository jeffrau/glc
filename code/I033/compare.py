import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "fac32050b8493b28d6cea1e42a753170e14bba3746fe14d0d195daf305251c8f"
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


import glc
from statistics import median
"""Eqs. (14)–(16). Compare each finite width with the collinear state."""
import csv, json
from fractions import Fraction
from math import sqrt

with open("result.json") as f:
    data = json.load(f)
s0, e0 = data["inf"]
values = {}
for band in ("1","2","3","4","inf"):
    slope, energy = data[band]
    assert len(energy) == 4 and abs(energy[1]) < 2e-13
    a, b = energy[2:]
    values[band, "Ising energy", 0] = energy[0]
    # Substitute the published crossing into E to obtain the common branch.
    values[band, "energy eta", 2] = slope + 6*a
    values[band, "energy eta^1.5", 3] = 6*sqrt(6)*(a+b)
    if band != "inf":
        # Solve for x = sqrt(A η) + B η with η = y − 1/2.
        A = -(slope-s0)/(a-e0[2])
        values[band, "crossing A", 2] = A
        values[band, "crossing B", 3] = -A*(b-e0[3])/(2*(a-e0[2]))

with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

def endpoints(row):
    e, moment = map(glc.Series, data[row["model"]])
    n = int(row["power"])
    assert e.order == moment.order == n
    # Estimate the unwanted negative singularity from the full-order moment.
    roots = []
    for m in range(1,n-1):
        if abs(2*m-(n-1))<=3:
            poles = moment.dlog_pade(m,n-1-m).poles
            negative = [p.real for p in poles if abs(p.imag)<1e-8 and p.real<0]
            if negative:
                roots.append(max(negative))
    a = -median(roots)
    series = moment if row["observable"].endswith("_M") else e
    h = glc.Series([0,2,-1]+[0]*(n-2))
    one = glc.Series([1]+[0]*n)
    # Eqs. (10),(13). Invert the Euler map after x′ = 2δ − δ².
    inverse = (a*h)/((1+a)*one-h)
    fits = [dict(r,transform=name) for name,u in [("Huse",h),("Euler-Huse",inverse)]
            for r in series.compose(u).ida_table(at=1,max_degree=4)["approximants"]]
    accepted = [r["value"] for r in fits if r["status"]=="accepted"]
    return median(accepted), json.dumps(dict(negative_poles=roots,approximants=fits))

results = []
for row in targets:
    fits = ""
    if row["x"]:
        actual, fits = endpoints(row)
    else:
        actual = values[row["model"],row["observable"],int(row["power"])]
    delta = actual - float(Fraction(row["source"]))
    status = "ungraded" if row["x"] else "match" if abs(delta)<=float(row["tolerance"]) else "mismatch"
    results.append(dict(row,actual=actual,residual=delta,status=status,fits=fits))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
