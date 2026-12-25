"""Compare with Butera and Comi, Phys. Rev. B 65, 144431 (2002) and hep-lat/0204007, Secs. VII-XIV.

The tables give, in powers of β = J/kT and with s = Sᶻ/S,
  nn    G = <s_0 s_δ> for nearest neighbours, Eq. (2)
  chi   χ = Σ_x <s_0 s_x>, Eq. (3)
  mu2   μ₂ = Σ_x x² <s_0 s_x>, Eq. (4)
  four  χ₄ = Σ_xyz <s_0 s_x s_y s_z>_c, Eq. (5), the fourth derivative of ln Z in the field.
The numbering here is that of hep-lat/0204007. The model scN or bccN has spin S = N/2. The papers
do not name the unit of length. The first term of μ₂ on the bcc lattice at S = 1/2 is 8β, one for
each neighbour, so it is the nearest-neighbour distance.

For S = 1 on the bcc lattice the paper prints χ = 2/3 β + 32/9 β + 464/27 β² + ... The reference
file keeps this as it stands, a constant 0 and a slope 38/9.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for model, run in result.items():
    lattice, S = model[:-1], Fraction(int(model[-1]), 2)
    nn, chi, mu2 = [0]*11, [0]*11, [0]*11
    for (x, y, z), correlation in run["pairs"]:
        r2 = x*x + y*y + z*z
        if lattice == "bcc":  # Lattice vectors (-1, 1, 1), (1, -1, 1) and (1, 1, -1).
            r2 = Fraction((-x+y+z)**2 + (x-y+z)**2 + (x+y-z)**2, 3)
        for n, c in enumerate(correlation):
            # GLC has -Sᶻ_i Sᶻ_j on each bond, the paper -s_i s_j = -Sᶻ_i Sᶻ_j/S².
            # That gives 1/S² for every power of β, and one more for the two spins.
            c = Fraction(c) / S**(2*n + 2)
            chi[n] += c
            mu2[n] += r2 * c
            if (x, y, z) == (1, 0, 0):
                nn[n] = c
    four = [Fraction(c) for c in run["four"]]
    if S != Fraction(1, 2):  # S = 1/2 was calculated with s = ±1 already.
        four = [c / S**(2*n + 4) for n, c in enumerate(four)]
    series[model, "nn"] = nn
    series[model, "chi"] = chi
    series[model, "mu2"] = mu2
    series[model, "four"] = four

# Longer series for S = 1/2 on the sc lattice, which has three bonds per site: G = (1/3) d(ln Z)/dβ.
ln_Z = [Fraction(c) for c in result["sc1"]["ln Z"]]
longer = {"nn": [n*c/3 for n, c in enumerate(ln_Z)][1:],
          "chi": [Fraction(c) for c in result["sc1"]["chi"]]}
for name, values in longer.items():
    assert values[:11] == series["sc1", name]  # The calculations agree where they overlap.
    series["sc1", name] = values

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
