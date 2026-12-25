"""Compare with Yang and Kim, Phys. Rev. B 79, 224417 (2009), Secs. II B and III A.

All values are coefficients of λⁿ in energies over J:
  kagome_vbs12, kagome_vbs36    ground-state energy per spin of the two valence-bond patterns
  kagome_dimer                  ε_0a, one dimer
  kagome_triangle, kagome_link  ε_2b and ε_2c, the group of dimers without the energy ε_0a of
                                each dimer, which is constant and only changes the power zero
  kagome_hexagon                three dimers on a hexagon at third order. The paper gives -3/128
                                for each of the three links and -9/128 more for the hexagon.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    energy = result[row["model"].removeprefix("kagome_")]
    calculated = energy[int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
