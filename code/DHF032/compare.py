"""Compare with Singh and Huse, Phys. Rev. B 77, 144415 (2008), Eqs. (2)-(7).

Kagome antiferromagnet, H = J Σ_<ij> S_i·S_j, with J = 1 on the dimers and λ on the other bonds. The
rows hold the coefficients of λⁿ in the ground-state energy per site, <S_i·S_j> on bonds A and B
and the spin gap, for the infinite lattice (kagome_bulk) and the 36-site cluster (kagome_finite).

The gaps differ from λ⁵ on. In first order the energy of the lowest pair of triplets has the slope
-1/2. A second pair, with the slope 3/4 and the same symmetry, mixes with it from third order on.
This lowers the gap by 0.001418 λ⁵ on both lattices, which is the difference from the paper.

Two energies differ in the last printed digit: λ⁸ on the infinite lattice, by a rounding, and λ⁷ on
the cluster, 0.00104019 against 0.00104012, probably a misprint.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
