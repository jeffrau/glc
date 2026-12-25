"""Compare with Betts, Elliott and Lee, Can. J. Phys. 48, 1566 (1970), Eqs. [9.1]-[9.7].

The paper gives (1/N) ln Z, the specific heat C/k per spin and Y/2 in powers of K = J/kT, with
    Y = (1/N) Σ_ij <a†_i a_j + a†_j a_i>,
which is the variance of Σ 2Sˣ per spin. A coefficient printed with dots is cut off, so it
allows one unit in its last digit.

Two terms disagree.
    sc   K⁹ in Y/2 is printed as 1462.8909. GLC gives 734.2074. The later series for Y itself in
         Can. J. Phys. 56, 409 (1978), Table 4b, has 1468.4147, twice the value from GLC.
    fcc  K⁷ in ln Z is printed as 31.24168. GLC gives 31.24167. The series of Reeve and Betts,
         J. Phys. C 8, 2642 (1975), Eq. (A2.1), sums to 3749/120 = 31.24167.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = float(Fraction(result[row["model"]][row["observable"]][int(row["power"])]))
    if row["observable"] == "Y":
        calculated /= 2

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
