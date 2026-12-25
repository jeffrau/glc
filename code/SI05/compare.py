"""Compare with Pan, Phys. Lett. A 374, 3225 (2010).

Dchi_over_2          coefficient of Kⁿ, K = J/D, in Dχ/2 at zero temperature, Eqs. (18) and (19)
ratiosc, ratiobcc    kT_N/J at D = 0, read from the solid lines of Figs. 1 and 2. The tolerance
                     is the drawing accuracy.

The zero-temperature series disagree from K² on. With z neighbours, GLC gives
(5/4)z + 4z(z - 1) for K². The first term comes from a single bond, the second from two bonds that
share a site. The published 131.25 (sc) and 239 (bcc) correspond to (15/8)z + 4z(z - 1). The exact
solution of two spins confirms 5/4. With the series written as A/(1 - 2zKA), the published A
exceeds that of GLC by z(5K²/8 + K³/8) through K³ on both lattices, so to this order only the
contributions of a single bond differ. The poles in Table 1 of the paper follow from its printed
series, so the coefficients are not misprinted.

For T_N the paper takes the average of μ(6,4) and μ(5,3) from Eq. (17).
The last lines printed give the average of μ(7,5) and μ(6,4), which Phys. Rev. B 79, 134414 takes
for the same two temperatures.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# At D = 0, χ/β = Σ a_n (βJ)ⁿ, ν_n = a_n/a_{n-1} and μ(n,m) = (n ν_n - m ν_m)/(n - m).
def average(a, n):
    """The average of μ(n,n-2) and μ(n-1,n-3)."""
    ν = [None] + [a[k]/a[k-1] for k in range(1, n + 1)]
    return ((n*ν[n] - (n-2)*ν[n-2])/2 + ((n-1)*ν[n-1] - (n-3)*ν[n-3])/2) / 2

for row in reference:
    if row["observable"] == "Dchi_over_2":
        calculated = result["T = 0"][row["model"]][int(row["power"])] / 2
    else:
        calculated = average(result["D = 0"][row["model"]], 6)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
for name, a in result["D = 0"].items():
    print(f"{name}: kT_N/J at D = 0 from μ(7,5) and μ(6,4) is {average(a, 7):.4f}")
