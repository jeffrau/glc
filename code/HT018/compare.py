import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "b0330ebbe56a38c3b867ce48fd95ae5dab21b23616490ca8d5ee9c4b3b55390c"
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
import json
import math
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)

# P[r,d,n] multiplies x^n / (2πm)^(2r) at nonzero Matsubara frequency.
# r = 0 denotes the zero-frequency part. J = 1, x = β.
P = {}
for d in range(13):
    for n in range(2,13):
        # The double commutator of Sz gives the nearest-neighbor sum rule.
        P[1,d,n] = (-4 if d == 0 else 2 if d == 1 else 0)*data["equal"][1][n-1]
    for r in range(2,6):
        # The two divergences of the conserved spin current give a lattice Laplacian.
        j = data[str(2*r-3)]
        for n in range(2*r,13):
            a = n-2*r+1
            lap = 2*j[d][a]-j[abs(d-1)][a]-(j[d+1][a] if d < 12 else 0)
            P[r,d,n] = 2*(-1)**(r+1)*lap
    P[6,d,12] = -data["infinite"][d][12]
    for r in range(1,7):
        assert abs(P[r,d,2*r]-(-1)**(r+1)*data["infinite"][d][2*r]) < 1e-10

    # Remove the nonzero Matsubara frequencies from the equal-time correlator.
    sums = [0,1/12,1/720,1/30240,1/1209600,1/47900160,691/1307674368000]
    for n in range(13):
        P[0,d,n] = data["equal"][d][n]-sum(sums[r]*P[r,d,n] for r in range(1,n//2+1))

with open("reference.csv", newline="") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    r = int(row["observable"][1:])//2
    n = 2*r+int(row["power"])
    # Inversion pairs ±d. Positive relaxation moments alternate in the Matsubara series.
    k = {"chain k=π/5":math.pi/5, "chain k=π":math.pi}[row["model"]]
    spectrum = P[r,0,n]+2*sum(math.cos(k*d)*P[r,d,n] for d in range(1,13))
    actual = spectrum if r == 0 or r % 2 else -spectrum
    error = actual-float(Fraction(row["source"]))
    status = "match" if abs(error) <= float(row["tolerance"]) else "outside"
    row.update(actual=actual,residual=error,status=status)

with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f,fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
