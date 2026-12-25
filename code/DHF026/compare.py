"""Compare with Schmidt, Dusuel and Vidal, Phys. Rev. Lett. 100, 057208 (2008), at Jz = 1/2.

  flux            energy per dimer without W_p, and the coefficient C_p of -W_p, Eqs. (11), (12)
  pair_x, pair_y  coefficients of -W_p W_{p+n1} and -W_p W_{p+n2}, Eq. (13)
  band            dispersion of the fermion without vortices, Eq. (15)
  Czz             coefficients of W_l or W_r and of W_u or W_d in <σᶻσᶻ> on a dimer, Fig. 5
  single          energy of one vortex, Fig. 2
  edge, vertical, horizontal   energy of two vortices beyond that of two single ones, Fig. 2
W_p is +1 without and -1 with a vortex. Where only a power is given, it is of Jx = Jy.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}

# The energy per dimer is half the mean negative level. Remove the shift of 5 by the field.
terms = {}
for Jy in [1, 0.5]:
    energy = {}
    for name in ["free", "full", "rows", "bands"]:
        level = np.mean(result[f"{name}, Jy {Jy}"], axis=0)
        level[0] -= 5
        energy[name] = level/2
    # Per dimer there is one W_p, one pair along n1 and one along n2. Their mean values are
    #   free 1, 1, 1    full -1, 1, 1    rows 0, -1, -1    bands 0, 1, -1.
    uniform = (energy["free"] + energy["full"])/2
    terms[Jy] = {"constant": (uniform + energy["rows"])/2,
                 "flux": (energy["full"] - energy["free"])/2,
                 "pair_x": (energy["rows"] - energy["bands"])/2,
                 "pair_y": (energy["bands"] - uniform)/2}
series["flux", "constant"] = terms[1]["constant"]
series["flux", "Jx2_Jy2"] = terms[1]["flux"]
for name in ["flux", "pair_x", "pair_y"]:
    # The sixth order is A Jx⁴Jy² + B Jx²Jy⁴: A + B at Jy = Jx and A/4 + B/16 at Jy = Jx/2.
    both, half = terms[1][name], terms[0.5][name]
    series[name, "Jx2_Jy4"] = (4*both - 16*half)/3
    series[name, "Jx4_Jy2"] = both - series[name, "Jx2_Jy4"]

# The fermion is a hole in the negative levels, at 5 minus the level. An amplitude t to r and
# to -r gives the energy -2t cos(k·r). At second order Eq. (15) contains
#   sin²kx = (1 - cos 2kx)/2  and  sin kx sin ky = [cos(kx - ky) - cos(kx + ky)]/2.
band = {r: np.array(t) for r, t in result["band"].items()}
series["band", "constant"] = 5 - band["0,0"]
series["band", "cos_x"] = -2*band["1,0"]
series["band", "cos_y"] = -2*band["0,1"]
series["band", "sin2_x"] = 4*band["2,0"]
series["band", "sin2_y"] = 4*band["0,2"]
series["band", "sin_x_sin_y"] = 2*(band["1,1"] - band["1,-1"])

# <σᶻσᶻ> is -2 times the projector onto the negative levels, between the two sites of the
# dimer. Two vortices change two of the W_p from 1 to -1.
Czz = {name: -2*np.array(result[name]) for name in ["no vortices", "left and right", "up and down"]}
series["Czz", "left_or_right"] = (Czz["no vortices"] - Czz["left and right"])/4
series["Czz", "up_or_down"] = (Czz["no vortices"] - Czz["up and down"])/4

# Total energies of the cells with vortices, up to the same constant.
total = {name: np.sum(result[name], axis=0)/2
         for name in ["vacuum", "far", "edge", "vertical", "horizontal"]}
series["single", "shift"] = (total["far"] - total["vacuum"])/2
for name in ["edge", "vertical", "horizontal"]:
    series[name, "shift"] = total[name] - total["far"]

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
