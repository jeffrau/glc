"""Compare with Papanicolaou and Spathis, J. Phys.: Condens. Matter 2, 6575 (1990).

Energies in units of A. Coefficients of (1/a)ⁿ = (J/A)ⁿ, with every cos²(k/2) and sin²k written
as a sum of cos(mk).
  ground_j                Eq. (3.3), E0/N. The term in δ^j.
  exciton_jm              Eq. (3.6), the exciton energy ω_k. The term in δ^j cos(mk).
  transverse_jm           Eq. (4.3), its weight f_k in the Sˣ structure factor, likewise
  lower, upper            Eq. (3.17), edges of the two-exciton continuum, 2 ∓ (4/a) cos(k/2).
                          The coefficient of cos(k/2)
  longitudinal_m          Eq. (4.15), total weight of pairs in the Sᶻ structure factor
and for each δ, where a bound pair exists (all k if |δ| > 2, k > 2π/3 if |δ| = 1)
  like_m, opposite_m      Eqs. (3.19) and (3.25), energy of a pair of equal or opposite Sᶻ
  pole_m, scattering_m    Eqs. (4.13) and (4.14), parts of the total weight in the bound pair and
                          in the continuum
Fig. 4 for δ = -1 and a = 10, the continuum of Eq. (4.10e) against x = ω/A at
  spectrum_6, _8, _10     k = π/2, 2π/3 and 5π/6
  peak                    Eq. (4.11), position of its maximum at k = π/2, the term in 1/a
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def cosines(k, values, highest):
    """Coefficients of cos(mk), m = 0, 1, ..., highest."""
    return np.linalg.pinv(np.cos(np.outer(k, range(highest + 1)))) @ values

k = 2*np.pi*np.array(result["momenta"])
deltas = ["1", "-1", "0", "3"]
powers = np.vander([float(d) for d in deltas], 3, increasing=True)  # δ⁰, δ¹, δ²
series = {}

# Ground state and one exciton. Fit the powers of δ.
ground = np.linalg.pinv(powers) @ [result[d]["ground"] for d in deltas]
for j in range(3):
    series["XXZ", f"ground_{j}"] = ground[j]
for name, key in [("exciton", "exciton"), ("transverse", "exciton weight")]:
    harmonics = np.array([cosines(k, result[d][key], 3) for d in deltas])
    for j, terms in enumerate(np.tensordot(np.linalg.pinv(powers), harmonics, 1)):
        for m in range(4):
            series["XXZ", f"{name}_{j}{m}"] = terms[m]

# Pairs. The continuum and the total weight do not depend on δ.
edges = np.linalg.pinv(np.cos(k/2)[:, None])[0] @ result["1"]["continuum"]
series["XXZ", "lower"], series["XXZ", "upper"] = [0, edges[0]], [0, edges[1]]
for m, terms in enumerate(cosines(k, result["1"]["total weight"], 1)):
    series["XXZ", f"longitudinal_{m}"] = terms
for d in ["1", "-1", "3"]:
    bound = result[d]["bound"]
    k_bound = [2*np.pi*pair["k/2π"] for pair in bound]
    like, opposite, weight, total = [np.array([pair[key] for pair in bound])
                                     for key in ["like", "opposite", "weight", "total weight"]]
    for name, values, highest in [("like", like, 1), ("opposite", opposite, 1),
                                  ("pole", weight, 2), ("scattering", total - weight, 2)]:
        for m, terms in enumerate(cosines(k_bound, values, highest)):
            series[d, f"{name}_{m}"] = terms

# Fig. 4. GLC gives the levels of a pair at most 80 sites apart. The structure factor in the
# continuum is the weight of a level divided by the distance between levels. With
# ω = 2 - W cos θ, where W is half the width of the continuum, the levels are almost evenly
# spaced in θ, and a polynomial through the six nearest gives the values between them.
a = 10
curves = {}
for name, levels in result["spectrum"].items():
    lower, upper = result["-1"]["continuum"][int(name.removeprefix("spectrum_"))]
    W = (upper - lower)/2/a
    energy, weight = np.array(sorted(levels)).T
    inside = abs(energy - 2) < W  # At k = 5π/6 the bound pair lies below the continuum.
    θ = np.arccos((2 - energy[inside])/W)
    density = weight[inside][1:-1] / (W*np.sin(θ[1:-1]) * (θ[2:] - θ[:-2])/2)
    curves[name] = W, θ[1:-1], density

def continuum(name, angle):
    """Sᶻ structure factor at ω = 2 - W cos(angle)."""
    _, θ, density = curves[name]
    near = np.argsort(abs(θ - angle))[:6]
    return np.polyval(np.polyfit(θ[near] - angle, density[near], 5), 0)

highest = max(np.linspace(0.2, 0.6, 4001), key=lambda angle: continuum("spectrum_6", angle))
series["-1", "peak"] = [0, -a*curves["spectrum_6"][0]*np.cos(highest)]

for row in reference:
    if row["x"]:
        W = curves[row["observable"]][0]
        calculated = continuum(row["observable"], np.arccos((2 - float(row["x"]))/W))
    else:
        calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
