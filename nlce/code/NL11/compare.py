"""Compare with Figs. 6, 7 and 13 of Smith et al., Phys. Rev. X 12, 021015 (2022).

  clean    heat capacity without vacancies, Fig. 6, in J/(K mol Ce)
  vacancy  heat capacity with 5% vacancies, Fig. 13, in the same unit
  chi      susceptibility with 14% vacancies, Fig. 7, in emu/(mol Ce Oe)
The heat capacities are the Euler averages of Eqs. (J6) and (J7),
    Euler 3 = (S2 + S3)/2,  Euler 4 = (S2 + 2 S3 + S4)/4,
with S_n the sum through n tetrahedra. The susceptibility is S2.

The curves of Fig. 7 include a constant from the higher crystal field levels, and the upper
three are shifted by 0.1. Both cancel in the compared quantity χ(T) - χ(T_highest), where
T_highest is the last temperature at which that curve is visible.
"""
import csv
import json
from math import cos, pi, sin
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("pieces.json") as f:
    pieces = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# S_n per site in terms of the totals of single clusters of n tetrahedra. 4a, 4b and 4c are
# the three shapes with four. The negative terms remove the smaller clusters inside them.
sums = {2: {"1": -3/2, "2": 1},
        3: {"1": 3/2, "2": -5, "3": 3},
        4: {"1": -1/2, "2": 10, "3": -21, "4a": 3, "4b": 6, "4c": 2}}

def average(kind, values, occupied):
    """S_2, S_3 and S_4 per lattice site, averaged over all placements of the vacancies.

    A piece of n spins appears when its n sites are occupied and its b neighbours in the
    cluster are vacant. Each entry of "clusters" is b and the number of such placements.
    """
    total = {}
    for key, piece in pieces[kind].items():
        for cluster, places in piece["clusters"].items():
            weight = sum(count*occupied**piece["sites"]*(1 - occupied)**b for b, count in places)
            total[cluster] = total.get(cluster, 0) + weight*np.array(values[key])
    return {n: sum(c*total[cluster] for cluster, c in terms.items())
            for n, terms in sums.items() if set(terms) <= set(total)}

def euler(S, n):
    """Euler average of S_2 ... S_n at every temperature"""
    return np.array([glc.euler(increments=np.diff(s, prepend=0).tolist(), start=1)
                     for s in zip(*(S[m] for m in range(2, n+1)))])

curves = {}
R = 8.31446261815324  # J/(K mol)
for name in ("A", "B", "Ap", "Bp"):
    if name in ("A", "B"):
        S = {n: np.array(result[name][str(n)]) for n in (2, 3, 4)}
    else:
        S = average("heat", result[name], 0.95)
    curves[name, "3"] = R*euler(S, 3)
    curves[name, "4"] = R*euler(S, 4)

# N_A g_z² μ_B²/3 in emu meV/(mol Oe). The 1/3 is the squared projection of a local z axis
# on a cubic axis, and 1 J/(T² mol) is 0.1 emu/(mol Oe).
g_z, mu_B, N_A, meV = 2.57, 9.2740100783e-24, 6.02214076e23, 1.602176634e-22
unit = 0.1*N_A*g_z**2*mu_B**2/(3*meV)
# The magnetic moment is along S^z = cosθ S^z̃ + sinθ S^x̃. The axis z̃ has coupling Jc, and x̃
# has Ja in the curves "abc" and Jb in "bac". The number after it is π/θ, with 0 for θ = 0.
chi_a, chi_b, chi_c = average("chi", result["chi"], 0.86)[2]
for name, chi_x in (("abc", chi_a), ("bac", chi_b)):
    for label, theta in (("0", 0), ("8", pi/8), ("4", pi/4)):
        curves[name+label, "2"] = unit*(cos(theta)**2*chi_c + sin(theta)**2*chi_x)

for row in reference:
    curve = curves[row["model"], row["power"]]
    if row["observable"] == "chi":
        T = result["T"]["chi"]
        calculated = curve[T.index(float(row["x"]))]
        calculated -= curve[T.index(result["highest"][row["model"][-1]])]
    else:
        calculated = curve[result["T"][row["model"]].index(float(row["x"]))]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

for panel in ("fig8b", "fig8d"):  # in units of the mean without spin flip
    with open(f"map-{panel}.json") as f:
        paper = json.load(f)
    readable = np.array(paper["mask"]) == ""
    difference = (np.array(result["maps"][panel]["values"], float)
                  - np.array(paper["values"], float))[readable]
    print(f"Fig. 8({panel[-1]}): average difference {abs(difference).mean():.4f}, "
          f"largest {abs(difference).max():.3f}")
