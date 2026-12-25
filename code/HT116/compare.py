"""Compare with Stolze, Viswanath and Müller, Z. Phys. B 89, 45 (1992), inset of Fig. 6.

The inset shows the coefficients Δ_k/J² against k (column x) for the boundary spin of the
isotropic chain. They come from the recursion method, Eqs. (B.4)-(B.10), and define
    ∫_0^∞ dt e^{-zt} <Sˣ_0(t) Sˣ_0>/<Sˣ_0 Sˣ_0> = 1/(z + Δ_1/(z + Δ_2/(z + ...))).
For the moments M_2k in result.json this means
    Σ_k (M_2k/M_0) yᵏ = 1/(1 - Δ_1 y/(1 - Δ_2 y/(1 - ...))).
"""
import csv
import json

with open("result.json") as f:
    M = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

A = [m/M[0] for m in M[::2]]  # power series in y
delta = []
while len(A) > 1:
    # Solve A = 1/(1 - y B) for the power series B = Δ (1 + ...). Then B/Δ is the next A.
    B = []
    for n in range(1, len(A)):
        B.append(A[n] - sum(A[j]*B[n-1-j] for j in range(1, n)))
    delta.append(B[0])
    A = [b/B[0] for b in B]

for row in reference:
    calculated = delta[int(row["x"]) - 1]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
