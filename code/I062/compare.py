"""Compare with Arlego and Brenig, Phys. Rev. B 78, 224415 (2008), Figs. 2 and 4.

The triplet energy is the Fourier sum of the hopping amplitudes t_l, Eqs. (7) and (8),
    ω(k) = Σ_l t_l cos(k·l),   with l and k in units of the plaquette lattice.
In reference.csv the model is b = J2/J1, and
    path2_08, path2_09, path2_10     Fig. 2, ω(k) at J1 = 0.8, 0.9, 1 for b = 0.2 and c = 0.12
    path15_09, path15_10, path15_11  Fig. 2, ω(k) at J1 = 0.9, 1, 1.1 for b = 0.15 and c = 0.76
    gap2, gap3, gap0                 Fig. 4, ω(0) against J1, summed to the order in "power"
    dlog2                            Fig. 4, ω(0) for b = 0.2 from the [3/1] Dlog Padé
For the dispersion x = 0, 1, 2, 3 stands for (0,0), (π,0), (π,π), (0,0), and for the gap x is J1.
The points were read from the PDF drawing. The tolerance is half the width of a line.

Most points of Fig. 2 disagree, and so do the curves of Fig. 4 with J2 ≠ 0. The fourth-order curves
of Fig. 4 agree if J2 is left out inside the plaquettes, as the last lines of the output show.
Eqs. (2) and (4) include it. The Dlog curve of the paper reaches zero at J1 = 1 and the calculated
one at 0.898, so reference.csv has no points of that curve beyond 0.898.
"""
import csv
import json
from math import exp, log
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def omega(run, x):
    """Coefficients of J1^n in ω(k) at the point x of the path."""
    k = (x, 0) if x <= 1 else (1, x - 1) if x <= 2 else (3 - x, 3 - x)
    return sum(np.cos(np.pi*np.dot(k, l))*np.array(t) for l, t in run)

def polynomial(coefficients, J1, order):
    return sum(coefficients[n]*J1**n for n in range(order + 1))

# The [3/1] approximant to ω'/ω = l0 + l1 J1 + l2 J1² + ... is
#     l0 + l1 J1 + l2 J1² + l3 J1³/(1 - J1/p),   p = l3/l4.
# Its integral is elementary, and ω(0) = 1 at J1 = 0. The curve ends at the pole p, where ω = 0.
gap = glc.Series(list(omega(result["0.2"], 0)))
l0, l1, l2, l3, l4 = (gap.derivative()/gap).coefficients
p = l3/l4

def dlog(J1):
    u = J1/p
    return exp(l0*J1 + l1*J1**2/2 + l2*J1**3/3 - l3*p**4*(log(1 - u) + u + u**2/2 + u**3/3))

for row in reference:
    J1, order = float(row["J1"]), int(row["power"])
    if row["observable"] == "dlog2":
        calculated = dlog(J1)
    else:
        x = float(row["x"]) if row["observable"].startswith("path") else 0
        calculated = polynomial(omega(result[row["model"]], x), J1, order)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# The gap at fourth order with and without J2 inside the plaquettes.
for b in ("0.2", "0.3"):
    rows = [row for row in reference if row["model"] == b and row["power"] == "4"]
    without = omega(result[f"{b} without internal J2"], 0)
    agree = [abs(polynomial(without, float(row["J1"]), 4) - float(row["source"]))
             <= float(row["tolerance"]) for row in rows]
    print(f"gap at b = {b}, fourth order:", sum(row["status"] == "match" for row in rows), "of",
          len(rows), "agree, and", sum(agree), "without J2 inside the plaquettes")
