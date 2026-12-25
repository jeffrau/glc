"""Compare with Oitmaa, J. Phys.: Condens. Matter 30, 155801 (2018), Tables 1-4.

Table 1 has the energy e and staggered moment M per spin in powers of λ, Eqs. (2) and (3).
Tables 2-4 have, per spin and in powers of K = J/k_B T, Eqs. (12)-(14),
    a: ln Z,  c: k_B T χ,  d: k_B T χ_s,
where χ and χ_s are the uniform and staggered susceptibilities.

Nine values disagree. In Table 1 the relative difference grows from 10⁻¹¹ at λ⁸ to 4 × 10⁻⁹
at λ¹². The cause is not known. Table 2 has two misprints, judged from the digits: d₆ is
0.02381494915674603, printed with "15" as "51", and a₈ is -0.00202436901274182, printed with
one 4 too many. In Table 4, c₆ is 82802129/36864 = 2246.1515028211806, and the last printed
digit is one too low.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    data, observable, n = result[row["model"]], row["observable"], int(row["power"])
    if observable == "a":
        calculated = data["ln Z"][n]
    elif observable == "c":
        calculated = data["chi"][n + 1]  # Multiplying by T = 1/β lowers the power by one.
    elif observable == "d":
        calculated = data["chi_s"][n + 1]
    else:
        calculated = data[observable][n]

    calculated = Fraction(calculated)
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
