"""Compare with Uhrig and Schulz, Phys. Rev. B 54, R9624 (1996), text before the continuum
density in Eq. (4), which is Eq. (3) in the preprint.

The paper gives the triplet energy and the weight of its peak to first order in λ,
    ω(k) = 1 - λ(1 - 2ᾱ) cos(2k)/2,
    4p0(k) = 1 - cos(k) - λ[cos(k) + 2ᾱ cos(2k)]/4,
where k is measured per spin. GLC gives ω(k), and p0(k) as the one-triplet weight of Sᶻ per spin.
"omega_a1_cos2" at power 1 is the coefficient of λ ᾱ cos(2k) in ω(k), and "pole" is 4p0.
A reference value of zero means that the printed formula has no such term.

The two weights differ. The total Sᶻ commutes with H, so p0 must vanish at k = 0. The printed
formula gives -λ(1 + 2ᾱ)/4 for 4p0 there. It contains only the correlation of the two spins that
each coupling between dimers joins. The same coupling also correlates the other spins of the two
dimers, and with them the first-order term is λ(1 - 2ᾱ)[1 - cos(k)] cos(2k)/2, as GLC finds.
The erratum, Phys. Rev. B 58, 2900 (1998), does not change the formula.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

k = np.pi*np.array(result["k/pi"])
series = {}
for name, quantity, factor in [("omega", "energy", 1), ("pole", "weight", 4)]:
    at0, at1 = [factor*np.array(result[f"alpha={alpha}"][quantity]) for alpha in (0, 1)]
    for n in range(4):
        # Coefficient of cos(nk), averaged over the Brillouin zone.
        wave = (2 if n else 1)*np.cos(n*k)/len(k)
        # The constant and the slope in ᾱ.
        series[f"{name}_a0_cos{n}"] = wave @ at0
        series[f"{name}_a1_cos{n}"] = wave @ (at1 - at0)

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
