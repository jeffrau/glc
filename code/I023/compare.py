import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "bf3edff8d6603599fcd11f97c0d93a2544c8844c1fbcae78845fa3582955ec62"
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
from fractions import Fraction as F
import numpy as np
data = json.load(open("result.json"))
rows = list(csv.DictReader(open("reference.csv")))
from numpy.polynomial import Polynomial as P
twist = data["twist"]
energy = P(twist["energy_per_site"]["coefficients"][:9])
rho = P(twist["stiffness_per_site"]["coefficients"][:8])
zr = (4*rho + P([1,-1])*energy.deriv()).cutdeg(7)
chi = np.array(data["field"]["susceptibility_per_site"]["coefficients"][:8])
matrix = np.array([[8*chi[j-k] if j>=k else 0 for k in range(8)] for j in range(8)])
zc2 = P(np.linalg.solve(matrix,zr.coef))
x = P([0]+[2.**-j for j in range(1,8)])
results = {"chi":8*chi, "rho":zr.coef, "rz":zr(x).coef, "cz":zc2(x).coef}

with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    out.writeheader()
    for row in rows:
        m, o, n = row["model"], row["observable"], int(row["power"])
        a = float(results[o][n])
        diff = a-float(F(row["source"]))
        assert np.isfinite(a)
        out.writerow(dict(row,actual=a,residual=diff,status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
