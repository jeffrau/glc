"""Compare with Repetowicz, Grimm and Schreiber, arXiv:cond-mat/9908088 (1999), Fig. 3.

The free energy per vertex is f(w) = Σ_n g_2n w²ⁿ, w = tanh(J/kT), Eq. (4), which leaves out
ln 2 + 2 ln cosh(J/kT). The figure shows the difference between the ratios of successive
coefficients and their asymptotic form, Eq. (7),
    r_2n = (n - 3)/(n w_c²) - g_2n/g_2n-2,
for the critical point w_c of the same tiling. The horizontal axis is 1/(2n).

Eq. (7) is used here as printed. The journal version, Mater. Sci. Eng. 294-296, 638 (2000), prints the
same sign. No point agrees, and nine of the ten would with the opposite sign. The other one is N = 76
at w¹². There the figure, read with the opposite sign, needs g_12/g_10 = 3.203. Table 5 of the
authors' longer paper, arXiv:cond-mat/9901001, gives 3.254, the value found here.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Critical points from Table 1, which the authors use in the figure.
critical = {"P1": 0.401440380, "P2": 0.395411099, "P3": 0.395082894}

r = {}
for name, run in result.items():
    # Substitute J/kT = w + w³/3 + w⁵/5 + ... in log Z per vertex.
    log_Z = [Fraction(c) for c in run["log Z"]]
    in_w = [Fraction(0)]*len(log_Z)
    for c in reversed(log_Z):
        in_w = [c] + [sum(in_w[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(log_Z))]
    # There are two edges per vertex, and ln cosh(J/kT) = w²/2 + w⁴/4 + ...
    g = {power: in_w[power] - Fraction(2, power) for power in range(4, len(log_Z), 2)}
    for power in range(8, len(log_Z), 2):
        n = power/2
        r[name.lower(), power] = (n - 3)/(n*critical[name]**2) - float(g[power]/g[power-2])

for row in reference:
    calculated = r[row["observable"], round(1/float(row["x"]))]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
