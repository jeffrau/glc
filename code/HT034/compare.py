import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "700157cd132b492bd04b6138e6c2401858687e3c5856eca8cd85fce28684bd5f"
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


"""Tables I–IV. Fit the computed heat capacity and Tχ as polynomials in α and δ²."""
import csv
import json
import re
from fractions import Fraction as F

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

def fit(samples, terms):
    # Solve all thermal orders together. Fractions avoid further rounding of GLC floats.
    def powers(x,d):
        return [F(x)**i * F(d)**j for i,j in terms]
    size = len(terms)
    matrix = [powers(x,d)+list(map(F,v)) for x,d,v in samples[:size]]
    for k in range(size):
        pivot = matrix[k][k]
        matrix[k] = [v/pivot for v in matrix[k]]
        for i,line in enumerate(matrix):
            if i!=k and line[k]:
                matrix[i] = [a-line[k]*b for a,b in zip(line,matrix[k])]
    poly = [line[size:] for line in matrix]
    for x,d,v in samples[size:]:
        for n,value in enumerate(v):
            total = sum(w*c[n] for w,c in zip(powers(x,d),poly))
            assert abs(float(total)-value) <= 2e-13
    return dict(zip(terms,poly))

terms = [(i,2*j) for j in range(6) for i in range(11-2*j)]
low = {"C": fit(data["heat"],terms), "Tchi": fit(data["response"],terms)}
high = {}
for k,obs in enumerate(["C","Tchi"],2):
    # Both β^n terms carry n powers of the mean exchange, including the T factor.
    chain = [(0,r[0],[F(v)*r[1]**n for n,v in enumerate(r[k])]) for r in data["chain"]]
    high[obs] = fit(chain,[(0,2*j) for j in range(10)])

for row in rows:
    obs,i,j = re.fullmatch(r"(C|Tchi) alpha\^(\d+) delta\^(\d+)",row["observable"]).groups()
    n = int(row["power"])
    actual = float((low if n<=10 else high)[obs][int(i),int(j)][n])
    residual = actual-float(F(row["source"]))
    row.update(actual=actual, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "outside")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
