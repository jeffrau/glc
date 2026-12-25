"""Compare with Koga, Kawakami and Sigrist, J. Phys. Soc. Jpn. 72, 938 (2003), Eqs. (4) and (5).

Energy per spin of the two Néel states, in powers of λ,
    E_I/N  = J/2 - J' - J'' + D - [J'²/E_I,1 + J''²/E_I,2] λ² + J [(J'/E_I,1)² + (J''/E_II,2)²] λ³
    E_II/N = -J' + D - [J'²/E_II,1 + J''²/(2 E_II,2) + J²/(4 E_II,3)] λ²
             + J [(J'/E_II,1)² + J''²/(E_II,2 E_II,3)] λ³
with E_I,1  = -2J + 3J' + 4J'' - 2D,    E_I,2  = -2J + 4J' + 3J'' - 2D,
     E_II,1 = 3J' - 2D,    E_II,2 = 4J' - J'' - 2D,    E_II,3 = J + 4J' - 2D.
The reference file has them evaluated at J = J' = 1 and D = -1.2. The model orthogonal_p_s is
Néel I or II (p = 1, 2) at J'' = s/4.

The λ³ term of Eq. (4) disagrees at J'' = 1/4 and 3/4. Its last denominator is printed as E_II,2,
an energy of the other state. The calculated values agree with E_I,2 in its place, as the last
lines of the output show. At J'' = 1/2 the two energies are equal.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# The λ³ term of Eq. (4) with E_I,2 in the last denominator, for J = J' = 1 and D = -1.2.
for s in (1, 2, 3):
    J2 = s/4
    E_I1, E_I2 = -2 + 3 + 4*J2 + 2.4, -2 + 4 + 3*J2 + 2.4
    calculated = result[f"orthogonal_1_{s}"][3]
    print(f"J'' = {J2}: GLC - Eq. (4) with E_I,2 = {calculated - 1/E_I1**2 - (J2/E_I2)**2:.1e}")
