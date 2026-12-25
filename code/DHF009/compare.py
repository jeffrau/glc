"""Compare with Coester et al., Phys. Rev. B 94, 125109 (2016), Eqs. (10), (11), (14), (15).

The paper prints each coefficient of kⁿ as a polynomial in the dimension d. The reference
file has these polynomials evaluated at d = 1, 2 and 3.
  CDHM_d  energy_per_dimer, triplet_gap in units of J, Eqs. (10) and (14)
  TFIM_d  energy_per_2h, gap_per_2h: energy per spin and gap over 2h, Eqs. (11) and (15)
  tfim_square  the same at d = 2, with the energy in units of h: twice Eq. (11)
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for d in [1, 2, 3]:
    dimers, ising = result[f"CDHM_d{d}"], result[f"TFIM_d{d}"]
    series[f"CDHM_d{d}", "energy_per_dimer"] = dimers["energy"]
    series[f"CDHM_d{d}", "triplet_gap"] = dimers["gap"]
    # The Ising model was solved with h = 1.
    series[f"TFIM_d{d}", "energy_per_2h"] = [c/2 for c in ising["energy"]]
    series[f"TFIM_d{d}", "gap_per_2h"] = [c/2 for c in ising["gap"]]
series["tfim_square", "energy"] = result["TFIM_d2"]["energy"]
series["tfim_square", "gap/2h"] = series["TFIM_d2", "gap_per_2h"]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# Eq. (10) disagrees at k⁶ and k⁷ in d = 3. Compare the difference with the energy that
# a closed ring of six dimers has beyond six dimers of an infinite ladder.
for row in reference:
    if row["status"] == "mismatch":
        n = int(row["power"])
        ring = result["ring"][n] - 6*result["CDHM_d1"]["energy"][n]
        print(f"k^{n}, d = 3: paper - GLC = {-row['residual']/ring:.6f} times a six-dimer ring")
