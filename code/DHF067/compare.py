"""Compare with Gelfand, Phys. Rev. B 53, 11309 (1996), Tables I and II.

Both tables list coefficients of powers of λ = J1/J2, with J2 = 1.
Table I, "rxy": the triplet's hopping by (x,y) lattice spacings, added over all equivalent
displacements and multiplied by 4. Its caption gives the dispersion as
    ε(q) = ¼ Σ_r (series r) × (average of cos q·r over the displacements equivalent to r).
Table II:
    8E   eight times the ground-state energy per spin
    chi  susceptibility χ(Q) at Q = (π,π). The paper does not say what it is counted per. Its
         value of 1 at λ = 0 is that per spin.
    gap  ε(Q)
    2CD  twice the product of C and D in ε(Q - q) = C + D q² + ..., which tends to the
         squared spin-wave velocity at the critical point
"""
import csv
import json
from collections import defaultdict
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

table1 = defaultdict(lambda: np.zeros(9))
C, D = np.zeros(9), np.zeros(9)
for x, y, t in result["hopping"]:
    t = np.array(t)
    small, large = sorted([abs(x), abs(y)])
    table1[f"r{large}{small}"] += 4*t
    # ε(Q - q) is the sum of t (-1)^(x+y) cos(q·r), here with q along x.
    C += (-1)**(x + y) * t
    D += (-1)**(x + y) * t * -x**2/2

series = {
    **table1,
    "8E": 8*np.array(result["energy"]),
    "chi": result["chi"],
    "gap": C,
    "2CD": 2*np.convolve(C, D)[:9],  # the product of two series, through λ⁸
}

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
