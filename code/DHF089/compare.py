"""Compare with Dusuel et al., Phys. Rev. B 81, 064412 (2010).

    energy          ground-state energy per bond, Eqs. (27) and (32), "per dimer" in the text of (32)
    gap             energy of one magnon at k = 0, Eqs. (28) and (33)
    t(x,y)          hopping of one magnon, Appendices A 1 and B 1
    lower, upper    energies of the two pair states at k = 0, Eqs. (29), (30), (34) and (35)
    pair_hh_x_y     hopping of a horizontal pair by (x, y) between bond centres, Appendices A 2
    pair_hv_x_y     and B 2. The pair stays horizontal or becomes vertical.
Powers of h for the TFIM and of λ for the XXZ model.

The paper gives the pair hopping of the TFIM to order 12. It is compared to order 10. In the XXZ
model it is compared to order 4. Beyond that it depends on the basis chosen for the dressed pair
states, and the energies do not.
Appendix B 1 has no t(3,1). The gap in Eq. (33) minus the listed terms is eight times GLC's t(3,1).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def total(hopping):
    """Sum over all displacements, the value at k = 0."""
    return [sum(c) for c in zip(*hopping)]

series = {}
for name, run in result.items():
    series[name, "energy"] = [e/2 for e in run["energy"]]  # two bonds per site
    series[name, "gap"] = total(run["magnon"].values())
    for r, t in run["magnon"].items():
        series[name, f"t({r})"] = t

    # At k = 0 horizontal and vertical pairs have the same energy and mix through hv. The sum of
    # hv is negative, so the even combination has the lower energy.
    same = total([t for key, t in run["pair"].items() if key.startswith("hh")])
    mixed = total([t for key, t in run["pair"].items() if key.startswith("hv")])
    series[name, "lower"] = [a + b for a, b in zip(same, mixed)]
    series[name, "upper"] = [a - b for a, b in zip(same, mixed)]
    for key, t in run["pair"].items():
        kind, r = key.split()
        x, y = map(Fraction, r.split(","))
        series[name, f"pair_{kind}_{x}_{y}"] = t

for row in reference:
    name = row["model"].split("_")[0]  # tfim or xxz
    calculated = series[name, row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
