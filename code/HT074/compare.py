"""Table I, p. 1218. Recover each power of the longitudinal exchange."""
import csv
import json
from fractions import Fraction as F
from math import factorial

with open("result.json") as f:
    data = json.load(f)
with open("table.csv") as f:
    rows = list(csv.DictReader(f))
keys = {(name, str(m), col) for name in ("chain", "square", "sc", "bcc")
        for m in range(1, 8) for col in ["total", *map(str, range(7))]}
if len(rows) != len(keys) or {(r["lattice"], r["power"], r["column"]) for r in rows} != keys:
    raise ValueError("Incomplete or repeated Table I keys")

# A pi rotation on one sublattice reverses the transverse exchange.
# At beta^m, fit a polynomial of degree at most (m-1)//2 in x^2.
values = {}
for name, grid in data.items():
    for m in range(1, 8):
        y = {F(x)**2: F(a[m])*factorial(m)*2**(m-1) for x, a in grid.items()}
        nodes = [j*j for j in range((m-1)//2+1)]
        coefficients = [F(0)]*4
        for j in nodes:
            poly = [y[j]]
            for k in nodes:
                if k != j:
                    poly = [(a-k*b)/(j-k) for a,b in zip([0]+poly, poly+[0])]
            for i,v in enumerate(poly):
                coefficients[i] += v
        if len(y) != 5 or any(sum(c*t**i for i,c in enumerate(coefficients)) != v for t,v in y.items()):
            raise ValueError("Inconsistent validation point")
        values[name,m,"total"] = y[1]
        for j in range(7):
            d = m-1-j
            values[name,m,str(j)] = coefficients[d//2] if d >= 0 and d%2 == 0 else F(0)

for r in rows:
    a = values[r["lattice"], int(r["power"]), r["column"]]
    delta = a - F(r["source"])
    r.update(actual=a, residual=delta, status="mismatch" if delta else "match")
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
