"""Compare with Lambeth and Stanley, AIP Conf. Proc. 10, 831 (1973), below Eq. (4b).

The paper writes the second moment as μ₂ = Σ_n B_n(ρ) xⁿ, with
    x = L(βJ_xy),  ρx = L(βJ_z),  L(K) = coth K - 1/K,
and prints the polynomials B_n(ρ) for the fcc Heisenberg model. In reference.csv "b2" with
power n is the coefficient of ρ² in B_n. All coefficients are compared through n = 6, then
the constant for n = 7 and 8 and the highest power of ρ for n = 7 to 9. The paper goes to n = 10.
The paper only gives μ₂ ∝ Σ_r r² C₂(r). The scale used here, the dot product of unit spins and
unit nearest-neighbour distance, is read off from B₁ = 4 + 8ρ: one bond gives <S_0·S_r> = x.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# M[a, b] is the coefficient of (βJ_xy)ᵃ (βJ_z)ᵇ in μ₂.
M = np.zeros((10, 10))

# The coefficient of βⁿ is Σ_b M[n-b, b] Rᵇ.
R = [float(key) for key in result["fcc"]]
for n in range(7):
    values = [moment[n] for moment in result["fcc"].values()]
    for b, coefficient in enumerate(np.polynomial.polynomial.polyfit(R, values, n)):
        M[n-b, b] = coefficient

# Terms with only one kind of bond, beyond order 6.
M[7:9, 0] = result["in plane"][7:9]

# Tχ(φ) = Σ_X c_X cos(φX) gives c_X, the sum of <Sˣ_0 Sˣ_r> over all r with the same |X|.
# In the stretched coordinates of reproduce.py r² = (X² + Y²)/4 + Z²/2. The three axes are
# equivalent, so μ₂ = Σ_r X² <S_0·S_r> = 3 Σ_X X² c_X.
X = np.arange(10)
c = np.linalg.solve(np.cos(np.outer(np.pi*X/9, X)), result["between planes"])
M[0, 7:10] = (3 * X**2 @ c)[7:10]

# K = L⁻¹(x), and row a of P holds Kᵃ in powers of x.
K = [0, 3, 0, 9/5, 0, 297/175, 0, 1539/875, 0, 126117/67375]
P = np.zeros((10, 10))
P[0, 0] = 1
for a in range(1, 10):
    P[a] = np.convolve(P[a-1], K)[:10]
B = P.T @ M @ P  # B[a, b] is the coefficient of xᵃ (ρx)ᵇ.

for row in reference:
    n, b = int(row["power"]), int(row["observable"][1:])
    calculated = B[n-b, b]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
