"""Compare with Camp, Saul, Van Dyke and Wortis, Phys. Rev. B 14, 3990 (1976), Tables I and II.

With Γ(r) = <S_0 S_r>/s², v = (s+1)K/3s and the nearest-neighbour distance as unit of length,
    Σ_r r² Γ(r) = (s+1)/3s Σ_n m_n vⁿ   (mu2, Table I, Eq. 10),
    Γ(nearest neighbour) = (s+1)/3s Σ_n c_n vⁿ   (nn, Table II, from Eqs. 9 and 11).
The model fccN has spin s = N/2.

GLC expands <S_0 S_r> = Σ_n g_n (K/s²)ⁿ. One free spin has <S²> = s(s+1)/3, so that
v = <S²> K/s² and the prefactor (s+1)/3s is <S²>/s². The coefficients of vⁿ are then
g_n/<S²>ⁿ⁺¹.

The tables give ten digits. Integers with ten digits are therefore rounded, and the tolerance is half
a unit in the last digit for them as well. Shorter integers are exact.

Seven entries differ. Two are misprints, m_8 for s = 2 and c_7 for s = 5/2: interpolating the other
columns of the tables in 1/s(s+1) also gives 2266301283 and 105716.678. The term c_12 for s = 1/2
is wrong in the paper. Three of the other four are cut off instead of rounded. The last is m_8 for
s = 1/2, where GLC gives 1800280954.5 and the paper 1800280955.5.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for two_s in range(1, 6):
    model = f"fcc{two_s}"
    s = Fraction(two_s, 2)
    S2 = s*(s + 1)/3
    mu2, nn = [0]*9, [0]*9
    for (x, y, z), correlation in result[model]:
        # Lattice vectors (0, 1, 1), (1, 0, 1) and (1, 1, 0), which have length √2.
        r2 = Fraction((y+z)**2 + (x+z)**2 + (x+y)**2, 2)
        for n, c in enumerate(correlation):
            mu2[n] += r2 * Fraction(c) / S2**(n+1)
            if (x, y, z) == (1, 0, 0):
                nn[n] = Fraction(c) / S2**(n+1)
    series[model, "mu2"] = mu2
    series[model, "nn"] = nn

# There are six bonds per site, so Γ = (1/6) d(ln Z)/dK for nearest neighbours.
# This continues the series for s = 1/2, where v = K, from order 8 to 12.
ln_Z = [Fraction(c) for c in result["ln Z"]]
longer = [n*c/6 for n, c in enumerate(ln_Z)][1:]
assert longer[:9] == series["fcc1", "nn"]  # Both calculations agree where they overlap.
series["fcc1", "nn"] = longer

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
