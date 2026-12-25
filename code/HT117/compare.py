"""Compare with Böhm et al., Phys. Rev. B 49, 417 (1994), inset of Fig. 1.

The inset shows the coefficients Δ_k for one spin ("site") and for the spin of a diagonal
chain ("diagonal") on the square lattice. It plots them against k^λ with λ = 1.54, so k = 6
and 7 are at 15.8 and 20.0. The column x is k. Eq. (6) defines the coefficients by
    ∫_0^∞ dt e^{-zt} C(t) = 1/(z + Δ_1/(z + Δ_2/(z + ...))).
For the moments M_2k in result.json this means
    Σ_k M_2k yᵏ = 1/(1 - Δ_1 y/(1 - Δ_2 y/(1 - ...))).
The three points are k = 6 and, for the diagonal, k = 7. At k = 7 the site marker is hidden.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

delta = {}
for name, M in result.items():
    A = M[::2]  # power series in y
    delta[name] = []
    while len(A) > 1:
        # Solve A = 1/(1 - y B) for the power series B = Δ (1 + ...). Then B/Δ is the next A.
        B = []
        for n in range(1, len(A)):
            B.append(A[n] - sum(A[j]*B[n-1-j] for j in range(1, n)))
        delta[name].append(B[0])
        A = [b/B[0] for b in B]

for row in reference:
    calculated = delta[row["model"]][int(row["x"]) - 1]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
