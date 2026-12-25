"""Compare with Ross, Savary, Gaulin and Balents, Phys. Rev. X 1, 021002 (2011).

The Curie-Weiss temperature, from χ = β C + β² D and D/C = k_B Θ, in terms of J1 to J4 or of
the exchange in local axes,
    Θ = -[2 gxy² (4J1 + J2 - 5J3 + 2J4) + 8 gxy gz (J1 + J2 + J3 - J4)
          + gz² (2J1 - J2 + 2J3 + 4J4)] / [6 k_B (2gxy² + gz²)],                        Eq. (B1)
    Θ = [gz² Jzz - 4 gxy² (J± + 2J±±) - 8√2 gxy gz Jz±] / [2 k_B (2gxy² + gz²)],        Eq. (B2)
and its value for the fitted parameters. With C = (2gxy² + gz²)/12 the first bracket is
-72 D and the second is 24 D.

Third neighbours in the spin-ice states, H = -J₃ Σ Sᶻ_i Sᶻ_j with J₃ = 3 Jz±²/Jzz, Eq. (G2).
The paper does not say which third neighbours it means. It has to be those with a common
neighbour halfway between them, since the coupling comes from flipping that spin.
Ring exchange on a hexagon, H = -K (S⁺S⁻S⁺S⁻S⁺S⁻ + h.c.) with K = 12 J±³/Jzz², Eq. (G1).
It splits the two alternating states by 2|K|, which does not test the sign of K.
"""
import csv
import json
from math import sqrt
import numpy as np

k_B = 0.08617333262  # meV/K

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

calculated = {}
for name, runs in result["susceptibility"].items():
    # Separate the coefficients of gxy², gz² and gxy gz.
    xy, zz, both = (runs[g][2] for g in ("1,0", "0,1", "1,1"))
    scale = -72 if name in ("J1", "J2", "J3", "J4") else 24
    calculated[name, "gxy2"] = scale*xy
    calculated[name, "gz2"] = scale*zz
    calculated[name, "gxy_gz"] = scale*(both - xy - zz)
calculated["Jzpm", "sqrt2_gxy_gz"] = calculated["Jzpm", "gxy_gz"]/sqrt(2)

_, C, D = result["fit"]
calculated["Eq3", "theta_CW_mK"] = 1000 * D/C/k_B

# The energies of the three ice states lie on the line E = constant - J₃ Σ Sᶻ_i Sᶻ_j.
E = [state["energy"][2] for state in result["ice"]]
ZZ = [state["third neighbours ZZ"] for state in result["ice"]]
slope, constant = np.polyfit(ZZ, E, 1)
calculated["Jzpm", "ferromagnetic_J3"] = -slope

lower, upper = result["ring"]
calculated["Jpm", "abs_K"] = (upper[3] - lower[3])/2

for row in reference:
    value = calculated[row["model"], row["observable"]]
    residual = value - float(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

print("Largest distance of an ice state from the line:",
      max(abs(slope*x + constant - e) for x, e in zip(ZZ, E)))
# Eq. (3) prints J1 to J4 to 0.01 meV.
gz = 1.80
gxy = 2.4*gz
change = sum(0.005*abs(calculated[J, "gxy2"]*gxy**2 + calculated[J, "gxy_gz"]*gxy*gz
                       + calculated[J, "gz2"]*gz**2) for J in ("J1", "J2", "J3", "J4"))
print("Rounding of J1 to J4 can change Θ by up to",
      round(1000*change/(6*k_B*(2*gxy**2 + gz**2))), "mK")
