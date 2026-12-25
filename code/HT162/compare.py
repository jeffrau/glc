"""Compare with Kawasaki and Tahir-Kheli, J. Magn. Magn. Mater. 15-18, 108 (1980), Eq. (2).

The paper gives the second and fourth frequency moments of <S_A(t) S_A> and <S_A(t) S_B> in terms
of the exchange constants, the concentrations and X = S(S+1)/3. For example
    <ω²>⁰⁰_AA = 8 C_A² X_A² (I₊ᴬᴬ)² (Z - Σ₁) + 8 C_A C_B X_A X_B (I₊ᴬᴮ)² Z,
with Z neighbours at distance δ and Σ₁ = Σ_δ cos K·δ.
reference.csv holds Eq. (2) evaluated for C_A = 2/5 of spin 1/2 and C_B = 3/5 of spin 1.
The model gives the lattice, the exchange constants and i for K = i/4 of a reciprocal vector.

00 is the zz correlation. +- is <S⁺ S⁻> = <Sˣ Sˣ> + <Sʸ Sʸ>, twice the xx correlation.

comparison.csv takes Eq. (1) as printed, and most values disagree. Without the 1/2 in its AB term
only the fourth AA+- moment disagrees. Three changes to its printed terms remove every difference:
    C_A² term:      4(-9X_B + 1) I₀ᴬᴬ (I₊ᴬᴬ)³ Σ₁ needs X_A in place of X_B,
    C_A² C_B term:  6 I₊ᴬᴬ I₀ᴬᴮ (I₊ᴬᴮ)² Z p₁ needs the opposite sign,
    C_A C_B² term:  -2 (I₀ᴬᴮ)² (I₊ᴬᴮ)² Z p₁ needs (I₊ᴮᴮ)² in place of (I₊ᴬᴮ)².
With them Eq. (2) also has the full spin rotation symmetry for I₀ = I₊. As printed it does not.
The last two count triangles (p₁ = 4 on the fcc lattice and 0 on the simple cubic one). A triangle
with one A and two B spins has a BB bond.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

correlations = {"AAzz": ("AzAz", 1), "ABzz": ("AzBz", 1), "AA+-": ("AxAx", 2), "AB+-": ("AxBx", 2)}

agree_without_half = 0
for row in reference:
    correlation, factor = correlations[row["observable"]]
    source, tolerance = float(Fraction(row["source"])), float(row["tolerance"])
    calculated, without_half = [
        factor*result[reading][row["model"]][correlation][int(row["power"])]
        for reading in ("as printed", "without 1/2")]
    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= tolerance else "mismatch")
    agree_without_half += abs(without_half - source) <= tolerance

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("without the 1/2 in Eq. (1):", agree_without_half)
