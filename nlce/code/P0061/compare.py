"""Compare with Figs. 2 and 4(b) of Sarkis et al., Phys. Rev. B 102, 134418 (2020). Yb2Ge2O7.

heat_3, heat_4  Fig. 2(f), magnetic heat capacity in J/(mol Yb K), through 3 or 4 tetrahedra.
kubo_3          Fig. 2(c), susceptibility in emu/(mol Yb), through 3 tetrahedra. The curve
                shows 1/(χ + χ0) with a constant χ0 that the paper does not print. The
                reference is therefore χ(T) - χ(18.81 K), from the inverses of two points
                read off the curve, and χ0 drops out.
The structure factor of Fig. 4(b) is also compared, on the authors' grid of momenta. Its scale
is arbitrary, so both maps are divided by their mean.
"""
import csv
import json
import numpy as np

R = 8.31446261815324             # J/(mol K)
curie = 0.37514809612095706      # N_A μ_B²/k_B in emu K/mol

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

T = result["T"]
for row in reference:
    at = T.index(float(row["x"]))
    if row["model"] == "kubo_3":
        chi = result["chi_3"]  # per spin in units of μ_B²/k_B, 1/K
        calculated = curie*(chi[at] - chi[T.index(18.81081186333)])
    else:
        calculated = R*result[row["model"]][at]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

with open("map-fig4b.json") as f:
    paper = json.load(f)
readable = np.array(paper["mask"]) == ""
difference = (np.array(result["maps"]["fig4b"]["values"], float)
              - np.array(paper["values"], float))[readable]
print(f"Fig. 4(b): average difference {abs(difference).mean():.4f} of the mean intensity, "
      f"largest {abs(difference).max():.4f}")
