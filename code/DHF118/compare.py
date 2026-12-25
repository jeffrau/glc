"""Compare with Brenig, Phys. Rev. B 67, 064402 (2003), cond-mat/0208472, Eq. (A1).

The paper prints the triplet energy E_T(k) through second order in j2 to j6, with j0 = 1.
  "t210", "j23"  coefficient of j2 j3 in front of cos 2kx cos ky + cos kx cos 2ky
  "t100", "j2"   coefficient of j2 in front of cos kx + cos ky
and so on, with "j0" for the energy of an isolated tetrahedron.
GLC gives the hopping amplitudes t(r) in E_T(k) = Σ_r t(r) exp(ik·r).

One term disagrees, j3 j4 in "t210". The amplitudes 1/108 for r = (2,1) and -1/36 for r = (2,-1)
differ, because the j4 bonds are not symmetric under reflection. With the equal ones at -r they
add up to -1/27. The printed -1/9 is four times the second amplitude. The unequal amplitudes also
give a term (2/27) j3 j4 (sin kx sin 2ky - sin 2kx sin ky), which the paper does not have.
"""
import csv
import json
from fractions import Fraction
from itertools import product

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def cosine(couplings, harmonic, order):
    """Coefficient of cos(l kx) cos(m ky) cos(n kz) with these couplings equal to 1."""
    vectors = set(product(*[(n, -n) for n in harmonic]))
    return sum(t[order] for r, t in result[couplings] if tuple(r) in vectors)

for row in reference:
    harmonic = [int(n) for n in row["model"][1:]]
    j = row["observable"][1:]
    order = int(row["power"])
    if order == 0:
        calculated = cosine("2", harmonic, 0)  # the same in every run
    elif order == 1:
        calculated = cosine(j, harmonic, 1)
    elif j[0] == j[1]:
        calculated = cosine(j[0], harmonic, 2)
    else:
        # With both couplings on, take away the two squared terms.
        calculated = cosine(j, harmonic, 2) - cosine(j[0], harmonic, 2) - cosine(j[1], harmonic, 2)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
