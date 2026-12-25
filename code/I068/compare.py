"""Compare with Papanicolaou and Spathis, J. Phys.: Condens. Matter 1, 5555 (1989).

Energies in units of A. Coefficients of (1/a)ⁿ = (J/A)ⁿ, with every cos²(k/2) and sin²k written
as a sum of cos(mk).
  exciton_jm      Eq. (3), the exciton energy ω_k. The term in δ^j cos(mk).
  transverse_jm   Eq. (4), its weight f_k in the Sˣ structure factor, likewise
  lower, upper    edges of the two-exciton continuum, 2 ∓ (4/a) cos(k/2), after Eq. (10).
                  The coefficient of cos(k/2)
and for each δ, where a bound pair exists (all k if |δ| > 2, k > 2π/3 if |δ| = 1)
  like_m          Eq. (11), 2 - (1/a) [δ + (4/δ) cos²(k/2)], a pair of equal Sᶻ
  opposite_m      Eq. (12), the same with the sign of δ reversed, a pair of opposite Sᶻ
Eqs. (11) and (12) give the range of k as |k| ≥ 2 arccos(δ/2). For δ = -1 this is 4π/3, outside
the zone, yet Fig. 2 shows the bound pair. The authors' later paper has 2 arccos(|δ|/2).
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

# One exciton. Fit the powers of δ.
for name, key in [("exciton", "exciton"), ("transverse", "exciton weight")]:
    harmonics = np.array([cosines(k, result[d][key], 3) for d in deltas])
    for j, terms in enumerate(np.tensordot(np.linalg.pinv(powers), harmonics, 1)):
        for m in range(4):
            series["XXZ", f"{name}_{j}{m}"] = terms[m]

# Two excitons. The continuum does not depend on δ.
edges = np.linalg.pinv(np.cos(k/2)[:, None])[0] @ result["1"]["continuum"]
series["XXZ", "lower"], series["XXZ", "upper"] = [0, edges[0]], [0, edges[1]]
for d in ["1", "-1", "3"]:
    bound = result[d]["bound"]
    k_bound = [2*np.pi*pair["k/2π"] for pair in bound]
    for name in ["like", "opposite"]:
        for m, terms in enumerate(cosines(k_bound, [pair[name] for pair in bound], 1)):
            series[d, f"{name}_{m}"] = terms

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
