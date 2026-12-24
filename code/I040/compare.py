import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "c40d3eec7e56be20de61d813c0a7f15d1c19026616c31f90e6cbcde171be6106"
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
from fractions import Fraction
from math import fsum

with open("result.json") as f:
    data = json.load(f)
values = {}

intensity,*moments = data["B1g"]
for i,moment in enumerate(moments,1):
    # Divide by the integrated intensity before comparing powers of x.
    rho = []
    for n,t in enumerate(moment):
        lower = fsum(rho[j]*intensity[n-j] for j in range(n))
        rho.append((t-lower)/intensity[0])
        values["B1g",f"rho{i}",n] = rho[n]

# Diagonal intensities start at x², leaving only two normalized orders.
# These ungraded partial sums also expand the variance before taking its square root.
for k in ("A1g","B2g"):
    I,Y,Z = data[k]
    mean,second = Y[2]/I[2],Z[2]/I[2]
    dmean = (Y[4]-mean*I[4])/I[2]
    dsecond = (Z[4]-second*I[4])/I[2]
    width = (second-mean**2+dsecond-2*mean*dmean)**.5
    print(k,"mean and width through normalized order two",mean+dmean,width)
A,B = data["A1g"][0],data["B2g"][0]
ratio = B[2]/A[2]
print("Intensity ratio through normalized order two",ratio+(B[4]-ratio*A[4])/A[2])

with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
with open("comparison.csv","w",newline="") as f:
    w = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    w.writeheader()
    for row in rows:
        a = float(values[row["model"],row["observable"],int(row["power"])])
        diff = a - float(Fraction(row["source"]))
        w.writerow(dict(row,actual=a,residual=diff,
                        status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
